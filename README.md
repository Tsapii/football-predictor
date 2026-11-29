# Foci predikciós rendszer

Az API-Football adataiból naponta kétszer (GitHub Actions) letölti az új meccseket, újratanul, tippeket ad a következő 7 nap meccseire (Over 1.5 / 2.5 / 3.5, BTTS, 1X2), és frissíti a dashboardot (GitHub Pages).

## Beüzemelés (egyszer)

1. Hozz létre egy új GitHub repót, és told fel ennek a mappának a tartalmát.
2. Repo → Settings → Secrets and variables → Actions → **New repository secret**: név `API_FOOTBALL_KEY`, érték az API kulcsod.
3. Repo → Settings → Pages → Source: **GitHub Actions**.
4. Actions fül → `daily-update` → **Run workflow**. Az első futás letölti a 3 szezont, és a játékosértékeléseket részletekben (futásonként ~2500 meccs), ezért az első 2-3 futás után lesz teljes az adat.
5. A dashboard címe: `https://<felhasználóneved>.github.io/<repo-neved>/`

Ezután minden automatikus. Ha a repód privát, a GitHub Pages-hez fizetős GitHub-csomag kell; publikus repónál ingyenes (az API kulcs a secretben marad, nem látszik).

## Helyi kipróbálás

```bash
pip install -r requirements.txt
python -m src.run --demo                 # szintetikus adat, API nélkül
export API_FOOTBALL_KEY=...              # éles:
python -m src.run --check                # liga ID-k ellenőrzése
python -m src.run                        # teljes futás
cd docs && python -m http.server         # dashboard: http://localhost:8000
```

## Hogyan működik

- **Adat:** `src/update.py`: ligánként/szezononként 1 kérés a meccsekhez, meccsenként 1 kérés a játékosértékelésekhez. A lezárt szezonokat csak egyszer tölti le.
- **Jellemzők:** `src/features.py`: csapatforma (utolsó 5/10), hazai/idegenbeli forma, tabella (az eredményekből újraépítve, adatszivárgás nélkül), Elo, játékosok átlag értékelése az utolsó 5 meccsen, pihenőnapok, a liga gólátlaga.
- **Modell:** `src/model.py`: gradient boosting + logisztikus regresszió keveréke minden piacra. Minden futáskor az összes lezárt meccsből újratanul. Előtte időrendi tesztet futtat (az utolsó 20%-on), az eredmény a dashboard „Teljesítmény" fülén látszik.
- **Piacok:** Over 1.5 / 2.5 / 3.5, mindkét csapat lő gólt, 1X2, valamint kombinált tippek: mindkét csapat lő gólt + hazai/vendég győzelem, hazai/vendég győzelem + Over 1.5 / 2.5 / 3.5, és hazai/vendég győzelem + Under 2.5 / 3.5. Az Over-kombinációknak külön modellje van, az Under-kombinációk a győzelem és az Over-kombináció különbségeként adódnak, így a tippek nem mondhatnak ellent egymásnak. Az odds-integráció és a heti hangolás a fő gólpiacokra épül, a kombinált piacok a saját modellből jönnek.
- **Poisson-erősség:** minden csapatnak van támadó és védekezési erőssége, amit a rendszer meccsről meccsre frissít (a régi meccsek hatása lassan csökken). Ebből minden meccsre várható gólszám és az abból számolt Over 1.5/2.5/3.5, mindkét csapat lő gólt és 1X2 valószínűség lesz, ezek a modell bemeneti jellemzői.
- **Kalibráció:** a modell nyers valószínűségeit egy kis logisztikus regresszió (Platt-skálázás) igazítja a mintán kívüli, időrendi előrejelzésekből megfigyelt gyakoriságokhoz. Csak akkor használja, ha az időrendi teszten mérhetően javít (Teljesítmény fül, „Kalibrálva" oszlop).
- **Hiányzó kulcsjátékosok:** a meccsenkénti játékoslekérésből (ki játszott, mennyit, hány gólt/gólpasszt termelt) a rendszer megtanulja, kik a csapat rendszeres kezdői (az utolsó 8 meccs legalább felében pályán voltak). Lezárt meccsnél azt nézi, hogy közülük ki nem lépett pályára, közelgő meccsnél az API sérült/eltiltott listáját (`injuries`, meccsenként 1 kérés) használja. A modell jellemzői: hány kulcsjátékos hiányzik, mekkora az értékelési súlyuk, és mennyi gól+gólpassz szokott tőlük jönni. A heti modellválasztás maga dönti el, hogy ez a jellemzőcsoport hasznos-e (`no_squad` opció).
- **Oddsok:** `src/odds.py`, `src/stack.py`: a rendszer minden futáskor lekéri a közelgő meccsek bookmaker-oddsait (alap: Bet365, `ODDS_BOOKMAKER`), és a tippel együtt eltárolja a vig nélküli piaci valószínűséget. Múltbeli oddsot nem kér le, ezért az első hetekben még a saját modell dönt. Piaconként, amint 200 lezárt meccs összegyűlt, időrendi teszten összeméri a saját modellt, a piacot és a kettő kombinációját, és automatikusan a legjobbat használja.
- **Heti modellválasztás:** `src/tuning.py`: hetente egyszer kipróbál 16 véletlen modellbeállítást és jellemzőkészletet 3 időrendi szeleten, és csak akkor vált, ha mérhetően jobbat talál. A napló a dashboard „Teljesítmény" fülén látszik. Kézzel: `python -m src.run --force-tune`.
- **Nyomkövetés:** a meccs előtti utolsó tipp rögzül, lezárás után a rendszer összeveti az eredménnyel (élő Brier-hiba, találati arány).
- **Tárolás:** az SQLite adatbázis a repo `data` ágán él (mindig 1 commit, nem hízik).

## Beállítások (`src/config.py`, környezeti változók)

`HISTORY_SEASONS` (hány korábbi szezon a jelenlegi mellett, alap 4), `PLAYER_BUDGET` (játékos-lekérés/futás), `UPCOMING_DAYS` (hány napra előre tippeljen). Új liga: vedd fel a `LEAGUES`-be az API-Football ID-jával.
