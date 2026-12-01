$ErrorActionPreference = 'Stop'
$specificationRoot = Split-Path -Parent $PSScriptRoot
$specificationQA = Join-Path $specificationRoot '.artifacts/specification-update'
$specificationWord = $null
try {
    $specificationWord = New-Object -ComObject Word.Application
    $specificationWord.Visible = $false
    $specificationWord.DisplayAlerts = 0
    $specificationInputs = @(
        @{ File = (Join-Path $specificationRoot 'docs/practice/ТЗ_Саядов.docx'); Output = 'before.pdf' },
        @{ File = (Join-Path $specificationQA 'ТЗ_Саядов_перевірка.docx'); Output = 'after.pdf' }
    )
    foreach ($specificationInput in $specificationInputs) {
        $specificationDocument = $null
        try {
            $specificationDocument = $specificationWord.Documents.Open($specificationInput.File, $false, $true, $false)
            $specificationDocument.Repaginate()
            $specificationDocument.ExportAsFixedFormat((Join-Path $specificationQA $specificationInput.Output), 17)
            Write-Output ($specificationInput.Output + ': ' + $specificationDocument.ComputeStatistics(2) + ' pages')
        } finally {
            if ($null -ne $specificationDocument) { $specificationDocument.Close(0) }
        }
    }
} finally {
    if ($null -ne $specificationWord) { $specificationWord.Quit(0) }
}
