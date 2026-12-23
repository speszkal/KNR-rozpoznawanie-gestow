# KNR-Rozpoznawanie-gestow
Projekt rekrutacyjny do sekcji Autonomia w Kole Naukowym Robotyków na Politechnice Warszawskiej.<br>

## Struktura projektu

```
KNR-Rozpoznawanie-gestow/
├── docs/
│   └── poses.md
├── models/
│   └── yolo26n-pose.pt
├── src/
│   └── pose_recognition/
│       ├── __init__.py
│       ├── config.py
│       ├── geometric_features.py
│       └── main.py
├── train/
│   └── data/
├── .gitignore
└── README.md
```
Folder `train/` zawiera cały kod i materiały do trenowania klasyfikatora. <br>
W folderze `src/` znajduje sie paczka `pose_recognition` która zawiera całą logikę programu wraz z plikiem `geometric_features.py` który odpowiada za przetwarzanie danych otrzymanych z modelu YOLO oraz liczenie dodatkowych cech. Jest on wykorzystywany zarówno podczas trenowania klasyfikatora jak i podczas samego rozpoznawania gestów.

## Setup guide
Projekt korzysta z bibliotek `ultralytics` oraz `sk-learn`. <br>
Po zainstalowaniu obydwu bibliotek należy uruchomić plik `main.py`. <br>
<br>
Do uruchomienia skryptu trenującego konieczne jest zainstalowanie paczki `pose_recognition` komendą 'pip install -e pose_recognition'. <br>
Po zainstalowaniu paczki (oraz bibliotek) skrypt uruchamia się za pomocą pliku `nazwa pliku.py`.
