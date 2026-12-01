param([string]$InputDocx, [string]$OutputPdf, [switch]$UpdateFields)
$ErrorActionPreference = 'Stop'
$InputDocx = [IO.Path]::GetFullPath($InputDocx)
$OutputPdf = [IO.Path]::GetFullPath($OutputPdf)
$reportWord = $null
$reportDocument = $null
try {
    $reportWord = New-Object -ComObject Word.Application
    $reportWord.Visible = $false
    $reportWord.DisplayAlerts = 0
    $reportDocument = $reportWord.Documents.Open($InputDocx, $false, (-not $UpdateFields), $false)
    if ($UpdateFields) {
        $reportDocument.Fields.Update() | Out-Null
        foreach ($reportTOC in $reportDocument.TablesOfContents) { $reportTOC.Update() }
        $reportDocument.Repaginate()
        foreach ($reportTOC in $reportDocument.TablesOfContents) { $reportTOC.UpdatePageNumbers() }
        $reportDocument.Save()
    }
    $reportDocument.Repaginate()
    $reportDocument.ExportAsFixedFormat($OutputPdf, 17)
    Write-Output ('Rendered pages: ' + $reportDocument.ComputeStatistics(2))
} finally {
    if ($null -ne $reportDocument) { $reportDocument.Close(0) }
    if ($null -ne $reportWord) { $reportWord.Quit(0) }
}
