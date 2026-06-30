# Описание алгоритма обучения

Пайплайн состоит из трёх последовательных этапов:
1. **Pretext** — самообучение энкодера на нормальных КТ
2. **GMM Fitting** — подгонка one-class моделей на замороженных признаках
3. **Inference** — принятие решения pass/reject по порогу

---

## Этап 1. Самообучение энкодера (Pretext)

**Файлы:** `train_pretext.py`, `algo/base_algo/simclr.py`, `algo/base_algo/nnclr_ContextAware.py`, `models/contrastive.py`, `models/base.py`

### 1.1 Входные данные

Каждый элемент датасета — это 3D-патч головного мозга (`.npz` / `.npy`), форма `D×H×W` при дефолтных настройках `50×50×50`, нормализованный в диапазон `[-1, 1]`. Обучение ведётся **только** на `split=train, label=0` (здоровые пациенты).

### 1.2 Аугментации (two-view strategy)

На этапе pretext (`step="pretext"`) каждый патч проходит через `DoubleHeadedTransform`: один и тот же пайплайн аугментаций применяется к одному патчу **дважды независимо**, давая два вида одного образца `(x_a, x_b)`.

Пайплайн аугментаций (`get_simclr_pipeline_transform`, `mode="train"`, `base_train="default"`):

| Трансформация | Параметры |
|---|---|
| `MirrorTransform` | оси `(2,)` — случайное отражение по оси глубины |
| `BrightnessMultiplicativeTransform` | множитель `[0.95, 1.1]`, per-channel |
| `GaussianNoiseTransform` | дисперсия `[0, 0.05]` |
| `GaussianBlurTransform` | sigma `[0.5, 1.5]`, разные sigma по каналам |

На валидации (`mode="val"` / `mode="fit"`) аугментации отсутствуют — только `NumpyToTensor`.

### 1.3 Архитектура модели

Выбор бэкбона через `--model_type`:

| Тип | Класс | z_dim |
|---|---|---|
| `resnet18`, `resnet34` | `base.ResNet_Encoder` | 512 |
| `resnet50` и выше | `base.ResNet_Encoder` | 2048 |
| `CNN3D` | `base.CNN3D` | `--z_dim` (default 512) |
| `VGG11/13/16/19` | `base.VGG` | `--z_dim` (default 512) |

Для патчей 50³ ResNet инициализируется с `cifar_stem=True` (уменьшенный первый слой свёртки без пулинга, чтобы не потерять пространственное разрешение).

Поверх бэкбона надстраивается проекционная голова:

- **SimCLR:** `Encoder → MLP(z_dim → 512)`
- **NNCLR:** `Encoder → MLP(z_dim → 512) → PredictionMLP(512 → 512)`

### 1.4 SimCLR

**Файл:** `algo/base_algo/simclr.py`

```
patch → aug_a → Encoder → flatten → ProjectionMLP → proj_a  ─┐
                                                               ├─ NT-Xent Loss
patch → aug_b → Encoder → flatten → ProjectionMLP → proj_b  ─┘
```

#### Функция потерь — NT-Xent (Normalized Temperature-scaled Cross Entropy)

Для батча размера `N` конкатенируются проекции обоих видов: `out = [proj_a; proj_b]`, размер `2N × D`.

1. **L2-нормализация** каждого вектора.
2. **Матрица схожести:** `S = out @ out.T / τ`, размер `2N × 2N`.
3. **Позитивные пары:** `(i, i+N)` — два вида одного патча. Позитивный лог: `pos_log[i] = (z_a[i] · z_b[i]) / τ`.
4. **Негативный знаменатель:** log-sum-exp по всем `2N-1` парам (кроме диагонали): `neg_log[i] = logsumexp(S[i, :] без диагонали)`.
5. **Loss:** `L = -mean(pos_log - neg_log)` по всем `2N` позициям (потеря симметрична).

Параметры по умолчанию: `τ = 0.5`.

### 1.5 NNCLR (используется при `--experiment nnclr`)

**Файл:** `algo/base_algo/nnclr_ContextAware.py`

NNCLR заменяет в позитивной паре один из видов на **ближайшего соседа из очереди** (memory queue), что позволяет сопоставлять семантически похожие патчи разных пациентов, а не только два вида одного.

#### Очередь (Memory Queue)

- Буфер `queue`: `[queue_size × 512]` — хранит нормализованные проекционные векторы.
- Дополнительно хранятся `queue_loc` (анатомическая область), `queue_pat` (ID пациента).
- FIFO-очередь: каждый батч вытесняет старые записи (указатель `queue_ptr`).
- Размер по умолчанию: `queue_size=64`.

#### Поиск ближайшего соседа (`find_nn`)

Для каждого вектора `z_i` из батча:
1. Вычисляется косинусная схожесть `z_i` с каждым вектором очереди.
2. Выбирается `argmax` — ближайший сосед `nn_i`.
3. Если `--context_aware True`: среди записей с тем же `patient_id` и той же анатомической локацией (`queue_loc`) берётся ближайший. Если таких нет — стандартный argmax.

По умолчанию `--context_aware False` — обычный глобальный поиск.

#### Функция потерь

```
x_a → Encoder → Proj → z_a; Pred → pred_a
x_b → Encoder → Proj → z_b; Pred → pred_b

nn_a = find_nn(z_a)  (из очереди)
nn_b = find_nn(z_b)  (из очереди)

Loss = 0.5 * (NTXent(pred_a, nn_b) + NTXent(pred_b, nn_a))
```

Предикционная голова `pred` используется вместо `proj` в качестве «запросчика» — это стандартный трюк из BYOL/NNCLR, предотвращающий коллапс без явного негативного семплирования между двумя ветками (сами `nn` — отрицательные примеры друг для друга в NT-Xent).

После каждого шага `z_a` батча добавляется в очередь.

### 1.6 Оптимизация

- Оптимизатор: `Adam` (по умолчанию), `lr=1e-4`, `weight_decay=1e-6`.
- Нормы и bias исключены из weight decay (`exclude_from_wt_decay`).
- LR-расписание: **линейный warmup → косинусный decay**:
  - warmup: первые `warmup_epochs × train_iters_per_epoch` шагов — линейный рост от 0 до `lr`.
  - decay: косинусное убывание от `lr` до 0 за оставшиеся шаги.
  - Расписание применяется **по шагам**, не по эпохам.

Дефолтные гиперпараметры:

| Параметр | Значение |
|---|---|
| `learning_rate` | `1e-4` |
| `weight_decay` | `1e-6` |
| `temperature` | `0.5` |
| `warmup_epochs` | `5` |
| `z_dim` | `512` |
| `batch_size` | `8` |

### 1.7 Мониторинг и чекпойнты

- Логируется `val/loss` в TensorBoard.
- `ModelCheckpoint` сохраняет лучший чекпойнт по `val/loss (min)`.
- Каждые 1000 батчей в TensorBoard визуализируется центральный срез `z=20` обоих видов.

---

## Этап 2. Подгонка one-class моделей (GMM Fitting)

**Файлы:** `train_latent_gen.py`, `latent_gen/ood_model.py`, `latent_gen/gmm_general.py`, `config/latent_model.py`

### 2.1 Извлечение латентных признаков

Замороженный энкодер (`.freeze()`, `torch.no_grad()`) прогоняет все тренировочные и валидационные патчи:

```python
z = experiment.encode(x)  # shape: [N, z_dim]
```

Признаки сохраняются в `<pretext_run>/latent_tmp/`:
- `train_data.npz` — только `label=0` (здоровые) из train split
- `valin_data.npz` — весь val split

Кэш пересчитывается только при `--resave True` или отсутствии файлов.

### 2.2 Гауссовая смесь (GMM)

Обучаются 4 модели параллельно с разным числом компонент:

| Модель | n_components |
|---|---|
| `GMM 1 Comp` | 1 |
| `GMM 2 Comp` | 2 |
| `GMM 4 Comp` | 4 |
| `GMM 8 Comp` | 8 |

#### Preprocessing

Перед EM нормализация латентного пространства: `z_norm = (z - mean) / std` по размерности признаков (per-dimension). Параметры нормализации сохраняются в модели (`in_means`, `in_stds`).

#### Алгоритм обучения (EM с k-means warm-start)

**Шаг 1 — k-means инициализация** (`k_means=True`):
EM запускается с ковариациями, зафиксированными как единичная матрица `I`, что эквивалентно алгоритму k-means. Это даёт хорошую начальную инициализацию центроидов.

**Шаг 2 — полный EM** (`k_means=False`):

*E-шаг* — вычисление «ответственностей» (мягкое назначение):
```
w_{ik} = softmax_k( log N(z_i | μ_k, Σ_k) + log π_k )
```
для каждого образца `i` и компоненты `k`.

*M-шаг* — обновление параметров:
```
π_k    = (1/N) Σ_i w_{ik}
μ_k    = Σ_i (w_{ik} / Σ_i w_{ik}) * z_i
Σ_k    = (1 / Σ_i w_{ik}) * Σ_i w_{ik} * (z_i - μ_k)(z_i - μ_k)^T + ε·I
```
Регуляризация ковариации: `ε = 1e-5` (предотвращает вырождение).

*Критерий сходимости*: `|log p(X)_new - log p(X)_old| < 1e-2` или `max_iter=1000`.

#### Логарифм правдоподобия и аномальный скор

```
log p(z) = logsumexp_k( log π_k + log N(z | μ_k, Σ_k) )
score(z) = -log p(z)
```

Чем выше `score` — тем менее правдоподобен патч под распределением нормы, тем более аномален.

### 2.3 Выбор порога

После обучения GMM порог вычисляется **на здоровой валидационной выборке**:

```python
threshold = np.quantile(scores_healthy_val, target_specificity)
```

Например, `target_specificity=0.95` означает, что порог ставится на 95-й перцентиль скоров здоровых валидационных патчей. Оценочный false reject rate = доля здоровых патчей с `score > threshold` ≈ 5%.

Порог сохраняется рядом с моделью в `gatekeeper_threshold.yaml`:
```yaml
threshold: <float>
target_specificity: 0.95
estimated_false_reject_rate_on_validation_healthy: <float>
decision_rule: pass_if_score_less_or_equal_threshold
```

---

## Этап 3. Inference (predict_gatekeeper.py)

**Файл:** `predict_gatekeeper.py`

1. Загружается замороженный энкодер из чекпойнта.
2. Загружается обученная GMM и её порог.
3. Для каждого патча из `split=test`:
   - `z = encoder.encode(patch)`
   - `score = -GMM.log_prob(z)`
   - `decision = "pass" if score <= threshold else "reject"`
4. Результаты агрегируются по `study_id` и сохраняются в CSV.

---

## Опциональный путь: Supervised CNN (train_cnn_latent.py)

Применяется только при наличии размеченных патологических КТ (`label=1`). Замороженный энкодер используется как feature extractor, поверх которого обучается линейный классификатор или небольшая голова. Не является основным режимом gatekeeper.

---

## Схема полного пайплайна

```
Здоровые КТ (label=0)
        │
        ▼
[Нарезка на патчи 50³]
        │
        ▼
[DoubleHeadedTransform] ──> (x_a, x_b)
        │
        ▼
[Encoder + ProjectionMLP]
     SimCLR: NT-Xent(proj_a, proj_b)
     NNCLR:  NT-Xent(pred_a, nn_b) + NT-Xent(pred_b, nn_a)
        │
        ▼ (замороженный энкодер)
[Извлечение латентных z для train+val]
        │
        ▼
[EM: GMM 1/2/4/8 компонент на z_train]
        │
        ▼
[Порог по 95-перцентилю score на z_val_healthy]
        │
        ▼
[Inference: score(z_test) vs threshold → pass/reject]
```
