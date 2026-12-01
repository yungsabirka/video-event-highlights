$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class SpecificationActiveWord {
 [DllImport("oleaut32.dll", PreserveSig=false)]
 private static extern void GetActiveObject(ref Guid clsid, IntPtr reserved, [MarshalAs(UnmanagedType.IUnknown)] out object result);
 public static object GetWord() { Guid clsid=new Guid("000209FF-0000-0000-C000-000000000046"); object result; GetActiveObject(ref clsid, IntPtr.Zero, out result); return result; }
}
'@
$specificationRoot = Split-Path -Parent $PSScriptRoot
$specificationWork = Join-Path $specificationRoot '.artifacts/specification-update'
$specificationRecord = Get-Content -LiteralPath (Join-Path $specificationWork 'verification.json') -Encoding UTF8 -Raw | ConvertFrom-Json
$specificationChanges = Get-Content -LiteralPath (Join-Path $specificationWork 'word_changes.json') -Encoding UTF8 -Raw | ConvertFrom-Json
$specificationFile = [System.IO.Path]::GetFullPath((Join-Path $specificationRoot 'docs/practice/ТЗ_Саядов.docx'))
$specificationReadStream = [System.IO.File]::Open($specificationFile, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
try {
    $specificationHashAlgorithm = [System.Security.Cryptography.SHA256]::Create()
    $specificationDiskHash = [BitConverter]::ToString($specificationHashAlgorithm.ComputeHash($specificationReadStream)).Replace('-','').ToLowerInvariant()
} finally {
    $specificationReadStream.Dispose()
    if ($null -ne $specificationHashAlgorithm) { $specificationHashAlgorithm.Dispose() }
}
if ($specificationDiskHash -ne $specificationRecord.source_sha256) {
    throw 'The disk file has changed. Preserve user edits before applying the revision.'
}
$specificationActiveApp = [SpecificationActiveWord]::GetWord()
$specificationActiveDocument = $null
foreach ($specificationOpenDocument in $specificationActiveApp.Documents) {
    if ($specificationOpenDocument.FullName -eq $specificationFile) { $specificationActiveDocument = $specificationOpenDocument; break }
}
if ($null -eq $specificationActiveDocument) { throw 'The intended assignment is not open in this Word instance.' }
if (-not $specificationActiveDocument.Saved) { throw 'There are unsaved user edits. Save or reconcile them before applying the revision.' }

# Locate and validate every replacement before changing any content.
$specificationParagraphRanges = @()
foreach ($specificationChange in $specificationChanges.paragraphs) {
    $specificationMatch = $null
    foreach ($specificationParagraph in $specificationActiveDocument.Paragraphs) {
        if ($specificationParagraph.Range.Text.TrimEnd([char]13) -eq $specificationChange.old) {
            $specificationMatch = $specificationParagraph.Range.Duplicate
            break
        }
    }
    if ($null -eq $specificationMatch) { throw 'An expected paragraph has changed in Word.' }
    $specificationMatch.End = $specificationMatch.End - 1
    $specificationParagraphRanges += @{ Range=$specificationMatch; Change=$specificationChange }
}
foreach ($specificationChange in $specificationChanges.cells) {
    $specificationCell = $specificationActiveDocument.Tables.Item(1).Cell($specificationChange.row,$specificationChange.column)
    if ($specificationCell.Range.Text.TrimEnd([char]13,[char]7) -ne $specificationChange.old) {
        throw 'An expected calendar cell has changed in Word.'
    }
}
foreach ($specificationItem in $specificationParagraphRanges) {
    $specificationOld = [string]$specificationItem.Change.old
    $specificationNew = [string]$specificationItem.Change.new
    $specificationPrefix = 0
    while ($specificationPrefix -lt [Math]::Min($specificationOld.Length,$specificationNew.Length) -and $specificationOld[$specificationPrefix] -eq $specificationNew[$specificationPrefix]) { $specificationPrefix++ }
    $specificationSuffix = 0
    while ($specificationSuffix -lt [Math]::Min($specificationOld.Length,$specificationNew.Length)-$specificationPrefix -and $specificationOld[$specificationOld.Length-1-$specificationSuffix] -eq $specificationNew[$specificationNew.Length-1-$specificationSuffix]) { $specificationSuffix++ }
    $specificationRange = $specificationItem.Range.Duplicate
    $specificationRange.Start = $specificationRange.Start + $specificationPrefix
    $specificationRange.End = $specificationRange.End - $specificationSuffix
    $specificationRange.Text = $specificationNew.Substring($specificationPrefix,$specificationNew.Length-$specificationPrefix-$specificationSuffix)
}
foreach ($specificationChange in $specificationChanges.cells) {
    $specificationRange = $specificationActiveDocument.Tables.Item(1).Cell($specificationChange.row,$specificationChange.column).Range.Duplicate
    $specificationRange.End = $specificationRange.End - 2
    $specificationRange.Text = [string]$specificationChange.new
}
$specificationActiveDocument.Save()
$specificationActiveDocument.Repaginate()
$specificationActiveDocument.ExportAsFixedFormat((Join-Path $specificationWork 'after-live.pdf'),17)
Write-Output ('Saved current assignment; ' + $specificationActiveDocument.ComputeStatistics(2) + ' pages. The document remains open in Word.')
[System.Runtime.InteropServices.Marshal]::ReleaseComObject($specificationActiveDocument) | Out-Null
[System.Runtime.InteropServices.Marshal]::ReleaseComObject($specificationActiveApp) | Out-Null
