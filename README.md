# XAI-Skin-Cancer

Trening bazowego CNN (uruchom z katalogu projektu, po przygotowaniu danych
w `src/dataset/data/images` oraz podziałów w `src/dataset/data/splits`):

```bash
venv/bin/python -m src.main --epochs 1 --batch-size 32 --num-workers 0
```

Można też uruchomić z katalogu `src` przy aktywnym środowisku `venv`:

```bash
python3 main.py --epochs 10
```

`src/train/train.py` zawiera `train`, `train_step` (jedna epoka treningu)
i `test_step` (walidacja). `src/evaluation/evaluation.py` zawiera `evaluate`
do ewaluacji modelu. Zbiór testowy jest oceniany po zakończeniu treningu.
Model zwraca logity dla 7 klas i korzysta z `CrossEntropyLoss`.

Dla treningu, walidacji i testu wypisywane są loss, Macro F1, accuracy
oraz F1 dla każdej klasy (MEL, NV, BCC, AKIEC, BKL, DF, VASC).
Macro F1 jest liczone z predykcji całego podziału, ze stałym zestawem 7 klas;
F1 dla klasy bez poprawnych predykcji wynosi 0. Każda metryka ma osobną
funkcję w `src/evaluation/metrics.py`. Funkcja straty to `CrossEntropyLoss`
z `reduction="mean"`. Średnia strata uwzględnia wagi próbek, jeśli podano wagi klas.
Historia zwracana przez `train` zawiera statystyki każdej epoki.

Metody ograniczania niezbalansowania są w osobnych plikach `src/imbalance`:

- `class_weights.py`: waga klasy = `N / (liczba_klas * liczność_klasy)`.
  Wagi liczone są tylko ze zbioru treningowego i używane w treningowej funkcji
  straty. Rzadkie klasy dostają większą karę za pomyłkę.
- `augmentation.py`: mocniejsze losowe kadrowanie, obroty, odbicia i delikatne
  zmiany kolorów. Dotyczy wyłącznie treningu. Zwiększa różnorodność obrazów,
  ale sama nie zmienia proporcji klas.
- `downsampling.py`: losuje bez powtórzeń tyle obrazów z każdej klasy, ile ma
  najrzadsza klasa. Losowanie jest odnawiane co epokę. Przy obecnym podziale
  daje to 82 obrazy na klasę, czyli 574 obrazy na epokę; pozostałe obrazy
  nie są usuwane z dysku.

Przykłady z katalogu `src`:

```bash
python3 main.py --epochs 10 --class-weights
python3 main.py --epochs 10 --strong-augmentation
python3 main.py --epochs 10 --downsampling
python3 main.py --epochs 10 --class-weights --strong-augmentation
python3 main.py --epochs 10 --downsampling --strong-augmentation
```

Domyślnie metody te są wyłączone. Wybierz wagi albo downsampling; program
odrzuca ich jednoczesne włączenie, aby nie korygować proporcji klas podwójnie.
Walidacja i test zachowują oryginalny rozkład klas, podstawowe transformacje
i nieważoną stratę, dzięki czemu można porównywać wyniki różnych metod.
Treningowa strata ważona nie jest bezpośrednio porównywalna ze stratą nieważoną.

Testy metryk i pojedynczej epoki na małym zbiorze syntetycznym:

```bash
venv/bin/python -m unittest src.train.test_training src.imbalance.test_imbalance -v
```

Przed dodaniem metod balansowania sprawdzono pełną epokę na CPU (7152 obrazów treningowych, 1432 walidacyjne,
1431 testowych; batch size 32, seed 42):

| Zbiór | Loss | Macro F1 | Accuracy |
| --- | --- | --- | --- |
| Train | 0.9493 | 0.1537 | 0.6696 |
| Validation | 0.9055 | 0.1576 | 0.6802 |
| Test | 0.9238 | 0.1577 | 0.6702 |

To kontrola działania kodu po jednej epoce, a nie docelowa jakość modelu.
Po dodaniu metod balansowania przechodzi 9 testów automatycznych, w tym
pojedyncze epoki CNN na małym zbiorze syntetycznym dla wag i downsamplingu.
