# PGE Ekstraliga 2027 — symulacja Monte Carlo

Eksperymentalny model Monte Carlo sezonu PGE Ekstraligi 2027 (10 000 iteracji) na podstawie założonych składów meczowych i ratingów Empirical Bayes.

Wynikowe procenty to **symulacja przy przyjętych założeniach**, nie skalibrowana prognoza bukmacherska ani oficjalna typowana tabela.

## Wymagania

- Python 3.10+
- zależności z `requirements.txt`

```bash
pip install -r requirements.txt
```

## Uruchomienie

W katalogu repozytorium:

```bash
python simulate_ekstraliga_2027.py
```

Skrypt czyta `sklady_meczowe_prognoza_2027.xlsx` (arkusz `Szczegóły`) i zapisuje:

| Plik | Opis |
|------|------|
| `wyniki_symulacji_2027.csv` | tabela zbiorcza (% play-off, złoto, medal, baraż, spadek) |
| `prognoza_2027.png` | heatmapa P(miejsce końcowe) |

## Backtest 2015–2026

```bash
python backtest_model.py
```

Dane: [Polish Speedway Database](https://speedway.com.pl/) (Ekstraliga + 1 liga).  
Dla sezonu **Y**: składy = zawodnicy, którzy realnie jeździli w Y; ratingi z sezonów **Y−1 / Y−2** (ten sam wzór Empirical Bayes + skala 1 ligi `×0.78`).  
Play-offy w backteście jak w modelu 2027 (top 4 / bottom 4) — historycznie bywał inny format (np. ćwierćfinały).

| Metryka (12 sezonów) | Wynik | Orientacyjny losowy baseline |
|----------------------|-------|------------------------------|
| Trafienie mistrza (max P(złoto)) | **4/12 (33%)** | ~12,5% |
| Trafienie spadkowicza | **6/12 (50%)** | ~12,5% |
| Śr. Spearman: prog. pkt RS vs realne pkt RS | **0,64** | ~0 |
| Śr. Spearman: śr. miejsce końcowe vs realne | **0,66** | ~0 |
| Śr. overlap top 4 (finał) | **3,0 / 4** | ~2 / 4 |
| Śr. P(złoto) dla realnego mistrza | **24%** | 12,5% |
| Śr. Brier (złoto) | **0,106** | ~0,109 (uniform) |

**Wniosek:** model dość dobrze ustawia **hierarchię tabeli** (korelacja ~0,6–0,7, top 4 zwykle 3/4), ale **kalibracja mistrza jest słaba** (Brier ≈ losowy). Duże wpadki przy dużych przetasowaniach składów / sezonach przełomowych (np. Lublin 2022: realny mistrz miał w modelu ~1% złota).

Szczegóły: `backtest_results.csv`, cache sezonów w `historical/`.

## Pliki w repo

- `simulate_ekstraliga_2027.py` — kod symulacji 2027
- `backtest_model.py` — walidacja historyczna
- `sklady_meczowe_prognoza_2027.xlsx` — składy meczowe / wejście 2027
- `backtest_results.csv` — podsumowanie backtestu
- `requirements.txt` — zależności Pythona

## Ograniczenia modelu

- Ranking sezonu wychodzi lepiej niż typowanie mistrza; procenty złota nie są dobrze skalibrowane.
- Składy meczowe 2027 są założeniem; transfery, kontuzje i decyzje trenerskie w trakcie sezonu nie są modelowane.
- Ratingi zawodników są stałe przez cały sezon (bez formy, regresji do średniej ani rotacji).
- Parametry (`HTA`, szum toru, siła prioru `k`, μ pozycji, kara zmęczenia kevlaru) są dobrane ekspercko, nie estymowane z danych.
- Juniorzy i rezerwowi bez historii mocno zależą od prioru pozycji.
- Statystyki z 1 ligi są skalowane (`×0.78`); to przybliżenie średniego spadku przy awansie.
- Backtest zna skład sezonu Y „po fakcie” (kto jeździł), ale nie zna ich formy z Y — tylko historię Y−1/Y−2; to nadal optymistyczne względem typowania przed sezonem.
