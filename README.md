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

Dla treningu, walidacji i testu wypisywane są loss, Macro F1 oraz accuracy.
Macro F1 jest liczone z predykcji całego podziału, ze stałym zestawem 7 klas;
F1 dla klasy bez poprawnych predykcji wynosi 0. Każda metryka ma osobną
funkcję w `src/evaluation/metrics.py`. Loss jest średnią po próbkach;
przekazywana funkcja straty powinna mieć `reduction="mean"` bez wag klas.
Historia zwracana przez `train` zawiera statystyki każdej epoki.

Testy metryk i pojedynczej epoki na małym zbiorze syntetycznym:

```bash
venv/bin/python -m unittest src.train.test_training -v
```

Sprawdzono pełną epokę na CPU (7152 obrazów treningowych, 1432 walidacyjne,
1431 testowych; batch size 32, seed 42):

| Zbiór | Loss | Macro F1 | Accuracy |
| --- | --- | --- | --- |
| Train | 0.9493 | 0.1537 | 0.6696 |
| Validation | 0.9055 | 0.1576 | 0.6802 |
| Test | 0.9238 | 0.1577 | 0.6702 |

To kontrola działania kodu po jednej epoce, a nie docelowa jakość modelu.
Trzy testy automatyczne również zakończyły się powodzeniem.
