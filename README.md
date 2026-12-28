# Camera Lap - licznik okrążeń RC

Okienkowa aplikacja w Pythonie (Tkinter + OpenCV + Pillow) do pomiaru czasów
okrążeń na torze RC. Kamera jest skierowana na linię start/meta, a autka są
rozpoznawane po kolorowych naklejkach (np. zielonych, czerwonych, niebieskich)
zaznaczonych raz na podglądzie. Program działa na Windows i Ubuntu.

## Najważniejsze funkcje

- podgląd obrazu z kamery USB na żywo,
- wybór kamery (automatyczne wyszukiwanie, lista indeksów, ponowne łączenie),
- zaznaczanie prostokątnego obszaru aktywacji (start/meta) myszką na podglądzie,
- definiowanie dowolnej liczby autek; każde autko może mieć kilka próbek kolorów
  (np. kilka naklejek),
- wykrywanie autek na podstawie progowania HSV + filtrowania powierzchni plamki,
- zliczanie okrążeń po wjechaniu w obszar aktywacji (z histerezą),
- **grace period między okrążeniami** (domyślnie 1,5 s) - ustawiany czas po
  przekroczeniu mety, w którym kolejne okrążenie tego samego autka nie jest
  zaliczane,
- **grace period pierwszego okrążenia** (domyślnie 3 s) - początkowe okno po
  starcie sesji, w którym przejazdy przez strefę są pomijane, żeby pierwsze
  „przetoczenie” autka przez linię mety nie zostało policzone jako okrążenie,
- **blokada kierunku przejazdu** (domyślnie włączona, wyłączalna) - kierunek
  wyścigu jest automatycznie ustalany po pierwszym przejściu i obowiązuje do
  końca sesji,
- tabela wyników na żywo: liczba okrążeń, ostatnie okrążenie, najlepsze,
  aktualnie mierzone okrążenie i czas łączny (duża, czytelna czcionka),
- ciemny motyw wyścigowy z pomarańczowo-czerwonymi akcentami, szachownicą,
  ikonami przycisków i zakładek (rysowanymi programowo, bez plików graficznych),
- sterowanie parametrami kamery w zakładce **Kamera**: zoom, ostrość/autofokus,
  ekspozycja/auto ekspozycja, czułość/ISO (Gain), balans bieli/auto WB,
  jasność, kontrast, nasycenie, ostrość obrazu i gamma (zależnie od sprzętu),
- wybór **FPS kamery** (15, 25, 30, 50, 60, 90, 120; domyślnie 30) i
  **rozdzielczości** (1280x720, 1920x1080, 640x480) z zapisem w profilu,
  automatycznym trybem MJPG (V4L2 od 20 FPS), wyborem backendu Windows (MSMF,
  awaryjnie DSHOW) i przyspieszaną pętlą przetwarzania przy wysokich
  wartościach (np. 90 FPS → 10 ms),
- diagnostyka strumienia i podgląd dostępnych trybów kamery V4L2 w aplikacji
  (bez instalowania `v4l-utils`),
- tryb wyścigu z ustawianym dystansem (np. 20 okrążeń) i dwoma trybami:
  **Kto pierwszy** oraz **Najlepszy czas** (najkrótsze pojedyncze okrążenie),
- baner z ustawieniami wyścigu, aktualnym liderem i wynikiem końcowym,
- dźwiękowy starter **5, 4, 3, 2, 1, START** z dużym odliczaniem na podglądzie
  (tony generowane lokalnie, bez dołączanych plików audio),
- przyciski Start / Pauza / Wznów / Zakończ sesję, automatyczna pauza przy
  utracie obrazu z kamery,
- zapis raportu sesji do pliku tekstowego,
- automatyczny profil sesji JSON z autkami, kolorami, strefą, ustawieniami i
  wybraną kamerą - autka rejestruje się tylko raz.

## Wymagania

- Python 3.10 lub nowszy (testowano na 3.12 i 3.15),
- system Windows 10/11 albo Ubuntu 22.04/24.04 (lub nowszy),
- kamera USB (wbudowana lub zewnętrzna),
- biblioteki z `requirements.txt`: `opencv-python`, `Pillow`, `numpy`.
- Tkinter jest częścią Pythona na Windows; na Ubuntu instaluje się go pakietem
  `python3-tk`.

## Instalacja i uruchomienie

### Windows

1. Zainstaluj Python 3.10+ z <https://www.python.org/downloads/>. Podczas
   instalacji zaznacz **Add python.exe to PATH** (Tkinter instaluje się razem
   z Pythonem).
2. Uruchom `run_windows.bat` (dwuklik lub z wiersza poleceń). Skrypt utworzy
   środowisko `.venv` obok projektu, zainstaluje zależności i uruchomi
   aplikację.

Ręcznie:

```bat
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python main.py
```

### Ubuntu

```bash
sudo apt update
sudo apt install python3 python3-venv python3-tk libgl1 libglib2.0-0
chmod +x run_ubuntu.sh
./run_ubuntu.sh
```

Ręcznie:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

Dostęp do kamery: użytkownik powinien należeć do grupy `video`
(`sudo usermod -aG video $USER`, następnie wylogowanie i ponowne zalogowanie).
Jeśli kamera nie jest widoczna, sprawdź `ls -la /dev/video*`.

## Pierwsze uruchomienie - krok po kroku

1. **Kamera.** Po starcie program wyszukuje dostępne kamery i próbuje podłączyć
   zapisaną wcześniej (domyślnie kamerę 0). Kamerę można zmienić listą
   rozwijaną, odświeżyć listę przyciskiem **Odśwież** i rozłączyć/podłączyć
   przyciskiem **Połącz / Rozłącz**. Na Linuxie lista pokazuje też nazwy
   urządzeń z `/sys/class/video4linux` (np. `Kamera 0: HP HD Webcam`,
   `Kamera 2: Xiaomi W90`), co ułatwia wybór właściwej kamery, gdy laptop ma
   wbudowaną kamerę. Przycisk **Zamroź obraz** zatrzymuje
   klatkę na podglądzie (przydatne przy precyzyjnym zaznaczaniu).
2. **Autka i kolory.** Przejdź do zakładki **Autka i kolory**:
   - kliknij **Dodaj auto** i podaj nazwę (np. `Czerwony Bolid`),
   - obraz zatrzyma się automatycznie; przeciągnij myszką prostokąt wokół
     samej kolorowej naklejki na karoserii,
   - program wyliczy próbkę koloru (HSV + RGB) i nada jej nazwę (np.
     `czerwony`); na podglądzie pojawi się ramka wykrytego autka,
   - aby dodać kolejną naklejkę temu samemu autku, zaznacz je na liście i
     kliknij **Dodaj kolor**,
   - przyciski **Zmień nazwę** i **Usuń zaznaczone** pozwalają zarządzać
     listą; zaznaczenie koloru (dziecka) i usunięcie usuwa tylko ten kolor.
   - Po zakończeniu kliknij **Wznów obraz**, aby wrócić do podglądu na żywo.
3. **Strefa start/meta.** W zakładce **Strefa start/meta** kliknij
   **Zaznacz strefę** i przeciągnij prostokąt wzdłuż linii start/meta (taki,
   przez który przejeżdżają autka). Obszar można usunąć przyciskiem
   **Usuń strefę**.
4. **Ustawienia wykrywania.** W zakładce **Ustawienia** dostrajasz suwaki
   (działają od razu na podglądzie, również na zatrzymanej klatce):
   - **Tolerancja odcienia (HSV)** - szerokość zakresu barwy wokół próbki;
   - **Margines nasycenia i jasności S/V** - tolerancja na cień i prześwietlenie;
   - **Minimalna powierzchnia plamki (%)** - odrzuca zbyt małe plamki (szum);
   - **Maksymalna powierzchnia plamki (%)** - odrzuca duże obiekty tła w tym
     samym kolorze;
   - **Grace period między okrążeniami (domyślnie 1,5 s)** - po zaliczeniu
     okrążenia przez dane autko kolejne przejście przez strefę w ciągu grace
     period jest ignorowane (zabezpieczenie przed podwójnym zliczeniem);
   - **Grace period pierwszego okrążenia (domyślnie 3 s, zakres 0-30 s)** -
     przez ten czas od startu sesji przejścia przez strefę są pomijane
     (zapis w raporcie jako `POMINIĘTO - grace period pierwszego okrążenia`).
     Po jego upływie pierwsze przejście kończy okrążenie nr 1. Ustawienie 0 s
     wyłącza ten dodatkowy okres ochronny.
5. **Wyścig (opcjonalnie).** W zakładce **Wyścig** zaznacz **Włącz tryb
   wyścigu**, ustaw liczbę okrążeń (domyślnie 20) i wybierz tryb:
   - **Kto pierwszy** - wygrywa pierwsze autko, które ukończy ustaloną liczbę
     okrążeń. Sesja kończy się automatycznie w chwili przekroczenia mety przez
     zwycięzcę, a pozostałe autka mają w klasyfikacji liczbę okrążeń z tej chwili.
   - **Najlepszy czas** - każde autko musi ukończyć ustalony dystans. Wygrywa
     autko z najkrótszym pojedynczym okrążeniem. Sesja kończy się automatycznie,
     gdy wszystkie autka ukończą dystans. Autko, które już ukończyło dystans,
     nie zbiera kolejnych okrążeń.
   Ustawienia wyścigu są blokowane na czas pomiaru i zapisywane w profilu.
   Wyścig można też zakończyć ręcznie przyciskiem **Zakończ sesję** - zwycięzcą
   zostaje wtedy autko z pełnym dystansem (jeśli żadne go nie ukończyło, wynik
   to „Brak zwycięzcy”).
   W zakładce jest też opcja **Dźwiękowy starter: 5, 4, 3, 2, 1, START**
   (domyślnie włączona, działa również bez trybu wyścigu). Po kliknięciu
   **Start sesji** na podglądzie pojawiają się duże cyfry 5, 4, 3, 2, 1, a przy
   każdej z nich odtwarzany jest krótki sygnał. Na ekranie pojawia się wtedy
   zielony napis **START** i odtwarzany jest wyższy, dłuższy ton - dopiero w tej
   chwili rusza zegar pomiaru. Odliczanie można przerwać przyciskiem
   **Anuluj start** (w miejsce „Zakończ sesję”) lub klawiszem **Esc**.
   W zakładce **Wyścig** znajduje się też opcja **Blokada kierunku przejazdu
   (auto po 1. przejściu)** - domyślnie włączona i działająca również bez trybu
   wyścigu. Po pierwszym przejściu pierwszego autka aplikacja automatycznie
   ustala kierunek przejazdu przez strefę (np. `lewo → prawo`, `prawo → lewo`,
   `góra → dół`, `dół → góra` lub ukośnie). Kolejne przejazdy w przeciwnym
   kierunku są ignorowane i trafiają do raportu jako `POMINIĘTO`. Kierunek jest
   ustalany od nowa przy każdej sesji, po zmianie strefy lub ustawienia.
   Blokadę można wyłączyć - wtedy liczone są przejazdy w obu kierunkach.
6. **Kamera (parametry).** W zakładce **Kamera** możesz na żywo zmieniać
   parametry kamery udostępniane przez OpenCV:
   - **FPS kamery** - wybór 15, 25, 30, 50, 60, 90 lub 120 FPS (domyślnie 30).
     Zmiana FPS ponownie łączy kamerę. Na Ubuntu (V4L2) od 20 FPS aplikacja
     najpierw prosi o kompresję MJPG (przy 1280x720 nawet 30 FPS nie zmieści
     się w YUYV na USB 2.0). Na Windows domyślnie używany jest MSMF (dla W90
     daje 1280x720@30, podczas gdy DSHOW tylko ~8-12 FPS), a DSHOW jest
     próbowany awaryjnie. Rzeczywisty FPS widać na pasku informacyjnym kamery;
     podczas łączenia pokazywana jest nazwa używanego backendu, np.
     `łączenie (MSMF)...`.
   - **Rozdzielczość** - wybór 1280x720 (domyślnie), 1920x1080 lub 640x480.
     Zmiana rozdzielczości ponownie łączy kamerę i jest zapisywana w profilu
     (`camera_width`, `camera_height`). Np. dla W90 na Ubuntu warto porównać
     1280x720 i 1920x1080, jeśli w 720p kamera nie osiąga 30 FPS.
   - **Diagnostyka strumienia** - linia pod wyborem FPS/rozdzielczości pokazuje na żywo:
     rozdzielczość, **format** (`MJPG`, `YUYV`, `YUY2`, ...), backend
     (`V4L2`/`MSMF`/`DSHOW`), zmierzony FPS, żądany FPS i FPS wynegocjowany
     przez kamerę, a dla formatów niekompresowanych także szacowaną
     przepływność (np. `~221 Mb/s (przy 30 FPS ~442 Mb/s)`). Na Linuxie format
     i FPS są odczytywane natywnie przez `VIDIOC_G_FMT`/`VIDIOC_G_PARM`
     (z awaryjnym odczytem z OpenCV). Pozwala to szybko rozpoznać, czy niski
     FPS wynika z formatu YUYV i braku przepustowości USB 2.0.
   - **Tryby kamery (V4L2)** - przycisk w zakładce **Kamera** (Ubuntu) wypisuje
     wszystkie tryby zgłaszane przez urządzenie: format, rozdzielczość i listę
     FPS-ów (odczyt natywny `VIDIOC_ENUM_FMT`/`ENUM_FRAMESIZES`/
     `ENUM_FRAMEINTERVALS`, bez `v4l2-ctl`). Pozwala sprawdzić, czy np.
     `1280x720 MJPG 30` istnieje i czy `1920x1080 MJPG 30` jest dostępne.
   - **Auto ekspozycja**, **Auto balans bieli**, **Autofokus** - przełączniki
     trybów automatycznych; przy włączonym trybie automatycznym powiązany suwak
     jest blokowany,
   - suwaki: **Zoom**, **Ostrość (ręczna)**, **Ekspozycja**, **Czułość / ISO
     (Gain)**, **Balans bieli (temperatura)**, **Jasność**, **Kontrast**,
     **Nasycenie**, **Ostrość obrazu** oraz **Gamma**.
   Wartość suwaka jest wysyłana do kamery po zwolnieniu przycisku myszy.
   Przycisk **Odczytaj z kamery** ponownie odczytuje aktualne wartości.
   Dostępność i zakresy zależą od kamery, sterownika i backendu (Windows:
   MSMF, awaryjnie DirectShow; Linux: V4L2). Parametry nieobsługiwane przez kamerę zostaną
   wyszarzone z etykietą `niedostępne`. Dla ekspozycji DirectShow używa
   wykładnika log2 (np. `-5 EV` = ok. 31 ms), a V4L2/MSMF jednostek 100 us.
   W kamerach USB ISO jest zwykle realizowane przez wzmocnienie (**Gain**).
7. **Sesja.** Kliknij **Start sesji**. Jeśli starter jest włączony, najpierw
   odbędzie się odliczanie 5-4-3-2-1-START; bez startera pomiar startuje od
   razu. Od tego momentu:
   - przejścia w czasie **grace period pierwszego okrążenia** (domyślnie 3 s
     od startu) są pomijane i nie tworzą okrążenia,
   - pierwsze przejście po tym czasie kończy okrążenie nr 1 (czas liczony od
     startu sesji), a kolejne kończą kolejne okrążenia (czas od poprzedniego
     przejścia),
   - **Pauza** wstrzymuje zegar i ignoruje przejazdy; **Wznów** kontynuuje pomiar
     bez doliczania czasu pauzy,
   - **Zakończ sesję** zapisuje podsumowanie do raportu tekstowego.
   - Jeśli obraz z kamery zaginie w trakcie pomiaru, sesja przechodzi w pauzę
     automatycznie. Po ponownym podłączeniu kamery kliknij **Wznów**.

### Tabela „Czasy i okrążenia”

| Kolumna | Znaczenie |
| --- | --- |
| Auto | nazwa autka z profilu |
| Okr. | liczba zaliczonych okrążeń; w trybie wyścigu jako `x/N`, np. `5/20` |
| Ostatnie | czas ostatniego zaliczonego okrążenia |
| Najlepsze | najkrótsze okrążenie w sesji |
| Aktualne | czas bieżącego okrążenia (rośnie na żywo; przed pierwszym przejazdem liczony od startu sesji; po ukończeniu dystansu w wyścigu `--:--.---`) |
| Łącznie | aktywny czas sesji w chwili ostatniego zaliczonego okrążenia |

Gdy tryb wyścigu jest włączony, nad tabelą pojawia się baner wyścigu. Przed
startem pokazuje dystans i tryb, w trakcie pomiaru aktualnego lidera (np.
`prowadzi Auto 1 (5/20 okr.)` albo najlepsze okrążenie), a po zakończeniu -
wynik i zwycięzcę.

## Pliki zapisywane przez aplikację

Pliki powstają w **katalogu, z którego uruchomiono program** (bieżący katalog
roboczy procesu; skrypty `run_windows.bat` i `run_ubuntu.sh` nie zmieniają go):

- `sesja_RRRRMMDD_HHMMSS.txt` - raport tekstowy UTF-8 z danej sesji: nagłówek
  (data, kamera, strefa, grace period między okrążeniami i pierwszego
  okrążenia, kierunek mety, ustawienia wyścigu i
  startera, autka i kolory), wszystkie zdarzenia (start, starter, okrążenia,
  ustawienie kierunku `KIERUNEK WYŚCIGU`, pominięte przejazdy `POMINIĘTO`,
  zmiany parametrów kamery `KAMERA | ...`, pauzy, wznowienia, koniec wyścigu,
  zakończenie) oraz podsumowanie z listą czasów okrążeń. Dla wyścigu raport
  zawiera dodatkową sekcję `--- WYŚCIG ---` z wynikiem i klasyfikacją
  (okrążenia, czas łączny, najlepsze okrążenie, status). Każda linia jest od
  razu zapisywana na dysk.
- `profil_sesji.json` - profil sesji zapisywany automatycznie obok raportów:
  autka, próbki kolorów, obszar aktywacji, parametry wykrywania, grace period
  między okrążeniami i pierwszego okrążenia,
  ustawienia wyścigu (włączenie, liczba okrążeń, tryb, dźwiękowy starter,
  blokada kierunku), wybrana kamera, jej **FPS** (`camera_fps`, domyślnie 30)
  oraz **rozdzielczość** (`camera_width`/`camera_height`, domyślnie 1280x720).
  Parametry kamery (zoom, ekspozycja, balans bieli itd.) nie są zapisywane
  w profilu - po podłączeniu aplikacja odczytuje ich aktualny stan z kamery
  (sprzęt zwykle pamięta ustawienia).
  Przy następnym uruchomieniu profil jest wczytywany automatycznie, więc autek
  nie trzeba rejestrować od nowa. Aby zacząć od pustej konfiguracji, wystarczy
  usunąć lub zmienić nazwę tego pliku.

Przykładowy fragment raportu:

```text
--- ZDARZENIA ---
[14:05:02.120] +00:02.120 | START SESJI
[14:05:02.120] +00:02.120 | STARTER | 5-4-3-2-1 | START
[14:05:02.120] +00:02.120 | WYŚCIG | 20 okr. | tryb: Kto pierwszy
[14:05:09.845] +00:09.845 | KAMERA | Zoom: 180
[14:05:09.845] +00:09.845 | KIERUNEK WYŚCIGU | lewo → prawo
[14:05:09.845] +00:09.845 | AUTO: Czerwony Bolid | OKRĄŻENIE: 1 | CZAS OKR.: 00:09.845 | ŁĄCZNIE: 00:09.845
[14:05:14.200] +00:14.200 | POMINIĘTO - zły kierunek | AUTO: Niebieski | wymagany: lewo → prawo | wykryty: prawo → lewo
...
[14:08:18.101] +03:18.101 | AUTO: Czerwony Bolid | OKRĄŻENIE: 20 | CZAS OKR.: 00:08.256 | ŁĄCZNIE: 03:18.101
[14:08:18.102] +03:18.102 | KONIEC WYŚCIGU (automatyczny) | Czerwony Bolid wygrywa: 20 okr. w czasie 03:18.102
```

## Jak działa wykrywanie i liczenie okrążeń

- **Próbka koloru.** Z zaznaczonego prostokąta odrzucane są piksele szare,
  czarne i białe (karoseria), a następnie wyznaczany jest średni odcień
  (z poprawną obsługą czerwieni na granicy 0/179) oraz zakresy nasycenia
  i jasności. Dzięki temu naklejka jest wykrywana także w cieniu i przy
  zmiennym oświetleniu, w granicach ustawionych suwakami.
- **Wykrywanie autka.** Dla każdego autka łączone są maski wszystkich jego
  próbek, czyszczone filtrem morfologicznym, a następnie wybierana jest plamka
  o powierzchni mieszczącej się w limitach. Jeśli autko ma kilka kolorów,
  wybierana jest największa/ najbliższa poprzedniej pozycji plamka.
- **Stabilizacja.** Tracker pamięta poprzednie położenie i prędkość, co
  ogranicza przeskakiwanie między podobnymi plamkami. Ta sama plamka nie może
  zostać przypisana dwóm autkom jednocześnie.
- **Obszar aktywacji.** Okrążenie jest zaliczane w chwili przejścia środka
  wykrytej plamki z zewnątrz do wnętrza strefy. Autko musi najpierw opuścić
  strefę, żeby kolejne wejście zostało policzone. Krótkie zaniki wykrycia
  (do ok. 0,8 s) nie resetują stanu. Pierwsza klatka po starcie sesji tylko
  ustala położenie autek, więc autko stojące w strefie w chwili startu nie
  dostaje natychmiastowego „darmowego” okrążenia.
- **Grace period pierwszego okrążenia.** Od startu sesji liczy się aktywny czas
  (bez pauz). Przejścia przez strefę w ciągu pierwszych 3 s (domyślnie, zakres
  0-30 s w zakładce **Ustawienia**) są ignorowane i trafiają do raportu jako
  `POMINIĘTO - grace period pierwszego okrążenia`. Dzięki temu autko, które
  zaraz po starcie przejedzie przez linię mety, nie dostaje fałszywego
  okrążenia nr 1. Pierwsze przejście po upływie tego okresu kończy okrążenie
  nr 1 (czas od startu sesji). Wartość 0 s wyłącza ochronę.
- **Grace period między okrążeniami.** Po zaliczeniu okrążenia timer
  zapamiętuje jego czas. Kolejne przejście tego samego autka jest liczone
  dopiero po upływie grace period (domyślnie 1,5 s, zakres 0-20 s w zakładce
  **Ustawienia**). Zapobiega to podwójnemu zliczeniu, gdy autko chwilowo
  opuści i ponownie wjedzie w strefę.
- **Kierunek przejazdu.** Przy włączonej blokadzie tracker zapamiętuje kilka
  pozycji autka sprzed wejścia do strefy i wyznacza wektor przejścia (np.
  poziomo, pionowo lub ukośnie). Pierwsze przejście w sesji ustala kierunek
  wyścigu, a kolejne przejazdy są przyjmowane tylko wtedy, gdy ich kierunek
  jest zbliżony (iloczyn skalarny wektorów >= 0,25). Przejazd w przeciwną stronę
  lub mocno odbiegający od kierunku wyścigu jest pomijany, oznaczany w tabeli
  statusu i zapisywany w raporcie. Po wyłączeniu blokady w zakładce **Wyścig**
  aplikacja liczy przejazdy w obu kierunkach. Jeśli autko pojawi się w strefie
  bez wcześniejszej historii pozycji, kierunek jest szacowany od najbliższej
  krawędzi strefy do jej wnętrza.
- **Parametry kamery.** Aplikacja korzysta z właściwości OpenCV `CAP_PROP_*`
  (`ZOOM`, `FOCUS`, `AUTOFOCUS`, `EXPOSURE`, `AUTO_EXPOSURE`, `GAIN`,
  `WB_TEMPERATURE`, `AUTO_WB`, `BRIGHTNESS`, `CONTRAST`, `SATURATION`,
  `SHARPNESS`, `GAMMA`). Polecenia trafiają do kolejki wykonywanej w wątku
  kamery, więc zmiana parametru nie blokuje podglądu. Na Ubuntu (backend V4L2)
  aplikacja odpytuje urządzenie przez `VIDIOC_QUERYCTRL`, pobiera rzeczywiste
  zakresy i od razu wyłącza opcje nieobsługiwane. Na Windows (MSMF, awaryjnie
  DirectShow) zakresy są orientacyjne, a brak wsparcia jest wykrywany przy
  pierwszej próbie. Zmiana suwaka odczytuje z kamery tylko zmieniany parametr (oraz
  powiązany z trybem automatycznym), a nie wszystkie naraz. Jeśli kamera
  odrzuci ustawienie (albo tryb automatyczny nie zmieni stanu po odczycie),
  kontrolka zostaje wyszarzona i oznaczona jako `niedostępne`. Przycisk
  **Odczytaj z kamery** ponownie odczytuje wartości i pozwala spróbować
  ponownie. Komunikaty OpenCV podczas odczytu i zapisu właściwości są na ten
  czas wyciszane, żeby terminal nie był zalewany ostrzeżeniami.
- **FPS, MJPG i backendy.** Kamera jest otwierana w rozdzielczości 1280x720
  z wybranym FPS. Na Ubuntu backend V4L2 od 20 FPS wymusza FOURCC `MJPG`:
  ustawia go przed rozdzielczością, ponownie po zmianie szerokości/wysokości
  (OpenCV V4L2 potrafi wtedy zgubić format), potem ustawia FPS i sprawdza
  odczytany FOURCC. Niekompresowane YUYV przy 1280x720 nie mieści się na
  USB 2.0 (np. Xiaomi/Imilab W90 potrafi wtedy spaść do ok. 15 FPS, mimo że
  obsługuje 720p30 w MJPEG). Na Windows domyślnie używany jest **MSMF**: parametry
  formatu (szerokość 1280, a przy FPS innym niż 30 także FPS) są przekazywane
  od razu w konstruktorze `VideoCapture`, bo późniejsza zmiana właściwości
  potrafi zawiesić strumień na kilkanaście sekund albo uszkodzić klatki.
  Pierwsze otwarcie W90 przez MSMF trwa ok. 25–30 s (na pasku widać
  `łączenie (MSMF)...`), ale potem kamera działa stabilnie 30 FPS. Jeśli MSMF
  nie otworzy kamery, próbowany jest awaryjnie DSHOW; gdy DSHOW zwraca czarne
  klatki albo mniej niż 65% żądanego FPS (a MSMF jest jeszcze dalej na liście),
  aplikacja odrzuca go i przechodzi do kolejnego backendu. Rzeczywisty FPS jest
  mierzony jako średnia w oknie 0,5 s (MSMF dostarcza klatki nierównomiernie,
  więc chwilowe 1/dt zawyżałoby wynik); jeśli jest niższy niż 80% wybranego
  (dla żądań ≥45 FPS), aplikacja pokazuje jednorazowe ostrzeżenie. Przy trybach
  powyżej 35 FPS pętla przetwarzania przyspiesza proporcjonalnie do zmierzonego
  FPS (60 FPS → ok. 15 ms, 90 FPS → ok. 10 ms, 120 FPS → ok. 7 ms), żeby
  wykrywanie odbierało każdą klatkę; podgląd na canvasie jest odświeżany ok.
  33 Hz, a tabela wyników ok. 12 Hz, żeby nie przeciążać Tkintera. Na Ubuntu
  listę dostępnych trybów (rozdzielczość, FPS, MJPG/YUYV) pokazuje przycisk
  **Tryby kamery (V4L2)** w zakładce **Kamera** oraz skrypt
  `diagnostyka_kamery.py` — bez potrzeby instalowania `v4l-utils`.
- **Skrypt diagnostyczny `diagnostyka_kamery.py`.** Uruchom go na Ubuntu bez
  otwartej aplikacji:
  ```bash
  .venv/bin/python diagnostyka_kamery.py
  ```
  Skrypt zapisuje `diagnostyka_kamery.txt` w katalogu repozytorium: listę
  wszystkich `/dev/video*` z nazwami i formatami, wersje systemu/OpenCV, tryby
  V4L2 wybranej kamery, kontrolki, pomiary surowego FPS dla MJPG 1280x720
  i 1920x1080 z buforem domyślnym/1/2/4, test auto/ręcznej ekspozycji
  (sprawdza, czy autoekspozycja w słabym świetle nie zrzuca FPS 30 → 15) oraz
  test `CameraStream` (ścieżka aplikacji bez GUI). Domyślnie skrypt sam wybiera
  kamerę, której nazwa zawiera
  `W90`/`Xiaomi`/`Imilab` (np. zamiast wbudowanej kamery laptopa HP); można też
  wymusić indeks przez `--index N` i zapisać wynik do innego pliku
  (`--output diagnostyka_w90.txt`). Plik można od razu Commitować i wypchnąć
  (`git add diagnostyka_kamery.txt && git commit -m "Diagnostyka kamery" &&
  git push`), żeby przesłać wyniki na drugi komputer.

## Ważne wskazówki i ograniczenia

- Każde autko powinno mieć **własny, unikalny zestaw kolorów** (np. czerwona
  naklejka = Auto 1, zielona = Auto 2, niebieska = Auto 3). Jeśli dwa autka mają
  identyczne kolory, programu nie da się rozróżnić, które jest które.
- Zaznaczaj możliwie ciasno samą naklejkę, unikając fragmentów tła w tym samym
  kolorze. Duże jednokolorowe przedmioty w kadrze (kubki, markery, ubrania)
  mogą być wykrywane - pomaga zmniejszenie maksymalnej powierzchni plamki.
- Kamera powinna być nieruchoma, a oświetlenie w miarę stabilne. Unikaj
  silnych odbić światła na naklejkach; w razie potrzeby zwiększ margines S/V
  lub tolerancję odcienia.
- Strefa start/meta powinna być na tyle szeroka, żeby autko nie przeskakiwało
  jej w jednej klatce, ale na tyle wąska, żeby autko opuszczało ją między
  okrążeniami.
- Pomiar opiera się na obrazie z kamery (zwykle 25-30 FPS), więc dokładność
  czasów jest ograniczona opóźnieniem kamery i przetwarzania (rzędu kilkudziesięciu
  milisekund). Do zastosowań hobbystycznych na torze RC jest to zwykle
  wystarczające.
- Blokada kierunku zakłada, że autka przejeżdżają strefę w podobny sposób. Jeśli
  kierunki przejazdów bardzo się różnią (np. raz poziomo, raz ukośnie pod dużym
  kątem), blokada może pominąć część przejazdów - wtedy zwiększ strefę lub
  wyłącz blokadę kierunku w zakładce **Wyścig**.
- Nie każda kamera udostępnia wszystkie parametry z zakładki **Kamera**.
  Typowe webcamy mają jasność, kontrast, nasycenie, gain i ekspozycję, ale
  zoom, ręczna ostrość czy temperatura balansu bieli występują tylko w
  niektórych modelach (kamery z autofokusem mogą nie mieć ręcznej ostrości,
  a kamery z zoomem cyfrowym często nie mają sprzętowego zoomu). Zapis ISO w
  kamerach USB to zwykle wzmocnienie sygnału - stąd suwak **Czułość / ISO
  (Gain)**. Zakresy wartości zależą od sterownika (np. jasność może być
  `-64..64` lub `0..255`), dlatego aplikacja pokazuje wartości surowe i sama
  dopasowuje zakres, gdy odczyt z kamery wykracza poza domyślny.
- Zmiana zoomu, ostrości lub ekspozycji w trakcie pomiaru może przesunąć obraz
  względem zaznaczonej strefy start/meta. Najlepiej ustawić parametry przed
  rozpoczęciem wyścigu; zmiany wykonane w trakcie sesji są zapisywane w
  raporcie jako `KAMERA | ...`.
- Program nie jest systemem antycheatowym - mierzy przejścia przez zaznaczony
  obszar i (opcjonalnie) ich kierunek, a nie pełną geometrię toru.

## Rozwiązywanie problemów

- **Brak obrazu / „Nie udało się otworzyć kamery”.** Sprawdź, czy kamera nie
  jest używana przez inny program (przeglądarka, komunikator). Kliknij
  **Odśwież**, wybierz inny indeks z listy (na Windows próbowane są indeksy
  0-5, na Ubuntu urządzenia `/dev/video*`) i kliknij **Połącz**. Na Ubuntu
  sprawdź uprawnienia do `/dev/video*` i grupę `video`.
- **Czarny podgląd na Ubuntu / błąd `libGL.so.1`.** Zainstaluj
  `sudo apt install libgl1 libglib2.0-0`.
- **Brak modułu `tkinter` na Ubuntu.** Zainstaluj `sudo apt install python3-tk`
  i utwórz środowisko wirtualne ponownie (albo uruchom `run_ubuntu.sh`, który
  sprawdzi ten warunek).
- **Autko nie jest wykrywane.** Upewnij się, że obraz nie jest zatrzymany
  (przycisk **Wznów obraz**), a następnie na zatrzymanej klatce zwiększ
  tolerancję odcienia i margines S/V, zmniejsz minimalną powierzchnię plamki
  albo dodaj dodatkową próbkę koloru. Sprawdź, czy prostokąt próbki obejmował
  kolorową naklejkę, a nie białą/czarną karoserię.
- **Wykrywane jest tło.** Zmniejsz maksymalną powierzchnię plamki, zmniejsz
  tolerancję odcienia / margines S/V lub dodaj autku bardziej charakterystyczny
  kolor.
- **Brak dźwięku startera.** Tony są generowane przez aplikację i odtwarzane
  przez system: na Windows przez `winsound`, na Ubuntu przez pierwszy dostępny
  program `paplay`, `pw-play`, `aplay`, `ffplay` lub `play` (PulseAudio/PipeWire
  lub ALSA). Jeśli żaden nie jest dostępny, używany jest awaryjnie systemowy
  dźwięk Tk. Sprawdź głośność systemową i urządzenie wyjściowe; w razie potrzeby
  zainstaluj `pulseaudio-utils` lub `alsa-utils`. Starter można też wyłączyć
  w zakładce **Wyścig**.
- **Parametry w zakładce Kamera są wyszarzone / `niedostępne`.** Kamera,
  sterownik lub backend OpenCV nie obsługuje danej właściwości (np. stała
  ogniskowa nie ma ręcznej ostrości, a tani webcam nie ma sprzętowego zoomu).
  Na Windows używany jest backend MSMF z awaryjnym DirectShow, na Ubuntu V4L2 - jeśli producent
  dostarcza własne narzędzie do ustawiania zoomu/ekspozycji, ustaw tam
  parametry przed uruchomieniem pomiaru. Przycisk **Odczytaj z kamery**
  odświeża wartości i ponownie włącza kontrolki po wcześniejszym odrzuceniu.
- **Wybrany FPS nie jest osiągany (np. 60 lub 90 FPS, a kamera działa ~30 FPS).**
  Sprawdź `v4l2-ctl --device /dev/video0 --list-formats-ext`: tryby 60/90 FPS
  zwykle są dostępne tylko przy 720p i kompresji MJPG (na Ubuntu aplikacja
  prosi o MJPG automatycznie od 20 FPS) albo tylko w niższej rozdzielczości.
  Np. Logitech Brio 4K ma 720p do 90 FPS, ale wymaga portu USB 3.0. Kamera
  może być podłączona przez wolny port USB 2.0 / hub. Wybierz najwyższy FPS,
  który kamera faktycznie oferuje w 1280x720.
- **Kamera pokazuje ~12 FPS zamiast 30 (np. Xiaomi/Imilab W90).** Na Windows
  DSHOW dla W90 daje tylko ~8–12 FPS (Xiaomi W90 jest kamerą USB 2.0; przy
  1280x720 DSHOW używa niekompresowanego YUYV). Aplikacja domyślnie używa
  MSMF, który dla W90 negocjuje 1280x720@30. Pierwsze połączenie przez MSMF
  może potrwać ok. 25–30 s — pasek kamery pokazuje wtedy
  `łączenie (MSMF)...`; jeśli po ~1 s od startu obrazu widzisz `-- FPS`, poczekaj
  na pierwsze okno pomiaru (0,5 s). Na Ubuntu sprawdź przyciskiem **Tryby
  kamery (V4L2)** w zakładce **Kamera**, czy tryb 1280x720 ma MJPG i 30 FPS;
  od 20 FPS aplikacja wymusza MJPG. Jeśli tryb ma 30 FPS, a aplikacja pokazuje
  ~15 FPS (format MJPG, kompresowany), to zwykle **autoekspozycja w słabym
  świetle**: kamera wydłuża ekspozycję kosztem połowy klatek (tryb nadal
  raportuje 30 FPS, a kontrola `auto_exposure` ma wartość 3 = auto). W zakładce
  **Kamera** odznacz **Auto ekspozycję** — aplikacja przełączy kamerę na tryb
  ręczny i jawnie zapisze aktualną ekspozycję (na V4L2 to od razu przywraca
  ~30 FPS) — a potem ustaw **Ekspozycję** na ok. 200–300 (20–30 ms; przy
  30 FPS maksymalna ekspozycja to ~33 ms), **Jasność** na 0 i doświetl scenę.
  Diagnostyka strumienia pokaże wtedy ostrzeżenie o niskim FPS przy
  autoekspozycji. Test auto/ręcznej ekspozycji można też wykonać skryptem
  `.venv/bin/python diagnostyka_kamery.py` (bez otwartej aplikacji). Jeśli
  kamera jest za hubem USB 2.0, podłącz ją bezpośrednio do portu USB. Ciemny
  obraz przy działającym podglądzie to zwykle zbyt niska ręczna ekspozycja
  lub zbyt duży gain — zwiększ ekspozycję (do ~300 przy 30 FPS) lub doświetl
  scenę.
- **Błędy V4L2 przy przesuwaniu suwaków na Ubuntu** (np. `VIDIOC_S_CTRL:
  Invalid argument`, `Unsupported property`, `VIDIOC_G_CTRL`). Aplikacja
  wykrywa dostępne kontrolki i ich zakresy natywnie przez `VIDIOC_QUERYCTRL`,
  przycina wartości do zakresu, pomija nieobsługiwane opcje i wycisza
  komunikaty OpenCV przy odczycie/zapisie. Jeśli mimo to pojawi się błąd,
  sprawdź listę kontrolek poleceniem `v4l2-ctl --list-ctrls --device
  /dev/video0` (pakiet `v4l-utils`) i porównaj ją z zakładką **Kamera**.
- **Uszkodzony profil `profil_sesji.json`.** Program pokaże ostrzeżenie i
  wystartuje z pustym profilem; usuń lub popraw uszkodzony plik. Raporty sesji
  `sesja_*.txt` są niezależne od profilu.

## Testy

Testy jednostkowe nie wymagają kamery ani ekranu:

```bash
python -m unittest discover -s tests -v
```

Po aktywacji środowiska wirtualnego na Windows:
`.venv\Scripts\python -m unittest discover -s tests -v`.

## Struktura projektu

```text
main.py                 # punkt uruchomienia
diagnostyka_kamery.py   # skrypt diagnostyczny (zapisuje diagnostyka_kamery.txt)
requirements.txt        # zależności Pythona
run_windows.bat         # uruchomienie na Windows (tworzy .venv)
run_ubuntu.sh           # uruchomienie na Ubuntu (tworzy .venv)
cameralap/
  app.py                # interfejs Tkinter, podgląd, rysowanie, sesja, wyścig
  camera.py             # wykrywanie kamer, wątek strumienia i kolejka poleceń
  camera_controls.py    # definicje parametrów kamery (CAP_PROP_*, zakresy, auto)
  v4l2_controls.py      # wykrywanie kontrolek i zakresów V4L2 na Linuxie (ioctl)
  colors.py             # próbki HSV, maski, tracker autek
  models.py             # model profilu, autek, kolorów, strefy i wyścigu
  sound.py              # generowanie tonów WAV i odtwarzanie startera
  storage.py            # profil JSON i raport tekstowy sesji
  timing.py             # pomiar czasu, okrążenia, strefa, tryby wyścigu
  ui_icons.py           # programowo rysowane ikony interfejsu (Pillow)
tests/
  test_camera_controls.py
  test_colors.py
  test_models_storage.py
  test_race.py
  test_sound.py
  test_timing.py
  test_ui_icons.py
```
