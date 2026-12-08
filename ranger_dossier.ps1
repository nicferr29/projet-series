# Range le dossier projet-series : data/, scripts/, figures/, rapports/.
# A lancer UNE fois, depuis le dossier projet-series, Excel fermé :
#     powershell -ExecutionPolicy Bypass -File .\ranger_dossier.ps1
# Les fichiers suivis par Git sont déplacés avec "git mv" (l'historique est
# conservé), les autres avec un simple déplacement.

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Ranger($fichier, $dossier) {
    if (-not (Test-Path -LiteralPath $fichier)) { Write-Host "  (absent) $fichier"; return }
    New-Item -ItemType Directory -Force -Path $dossier | Out-Null
    git ls-files --error-unmatch -- "$fichier" 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) { git mv -- "$fichier" "$dossier/" }
    else { Move-Item -LiteralPath $fichier -Destination $dossier }
    Write-Host "  $fichier -> $dossier/"
}

Write-Host "Données"
foreach ($f in "donnees_combinees_horaire.xlsx", "donnees_combinees_journalier.xlsx", "donnees_preparees.xlsx") { Ranger $f "data" }

Write-Host "Scripts"
foreach ($f in "etape1_preparation.py", "etape2_reference.py", "etape3_modeles.py", "etape3_pluie_journee.py",
               "etape4_evaluation.py", "etape5_analyses.py", "graphiques_presentation.py") { Ranger $f "scripts" }

Write-Host "Graphiques"
Get-ChildItem -File -Filter "etape*.png" | ForEach-Object { Ranger $_.Name "figures" }

Write-Host "Rapports"
foreach ($f in "rapport_projet.html", "resume_projet.html") { Ranger $f "rapports" }

Write-Host "Illustrations de présentation"
foreach ($f in "Fortes affluences.jpeg", "Infographie de saisonnalité cycliste ludique.png",
               "Tendance cycliste à Rennes en hausse.png") { Ranger $f "presentation/illustrations" }

Write-Host ""
Write-Host "Terminé. Vérifiez avec : git status"
Write-Host "Puis : git add -A ; git commit -m 'Range le projet en dossiers' ; git push"
