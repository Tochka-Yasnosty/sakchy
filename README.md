# Сакчы · ClearBrain CT Gatekeeper

**Татарское название: Сакчы — «страж».**  
Проект компании [«Точка Ясности»](https://github.com/Tochka-Yasnosty).

Экспериментальный страж на входе КТ-пайплайна: проверяет исследования перед дальнейшей обработкой. Значение слова сверено по [татарско-русскому словарю](https://www.rodon.org/other/trs.htm).

Экспериментальный контроль входных КТ головного мозга с self-supervised encoder и one-class моделями, включая GMM.

## Статус и место в проектах компании

Исследовательский компонент КТ-направления, связанный с [nur](https://github.com/Tochka-Yasnosty/nur). Решения pass/reject являются выходом эксперимента, а не подтверждением клинической пригодности исследования.

## Репозиторий

- Имя репозитория: `sakchy` (Сакчы).
- Предыдущее имя в организации: `clearbrain-ct-gatekeeper`.
- Текущий адрес: https://github.com/Tochka-Yasnosty/sakchy
- Прежнее имя: `qamaletdinov/headct-ssl-gmm-gatekeeper`. История Git сохранена при переносе.
- Кодовое название используется для внутреннего обозначения проекта; имя пакета и команды запуска определяются технической документацией ниже.

## Техническая документация


## Формат данных

Основной контракт проекта: CSV-манифест.

```text
patient_id,study_id,path,label,split,patch_id,coordinates
```

Обязательные колонки:

- `patient_id`: идентификатор пациента;
- `path`: путь к `.npz` или `.npy` патчу относительно `DATASET_LOCATION` либо абсолютный путь;
- `label`: `0` для здорового исследования. Если позже появится размеченная патологическая validation/test выборка, можно использовать `1` для патологий только для оценки качества;
- `split`: `train`, `val` или `test`.

Файл `.npz` должен содержать ключ `image` или `data` с массивом формы `D,H,W` либо `1,D,H,W`.

## Установка


```bash
uv python install 3.10
uv venv --python 3.10
uv sync
```

Для чтения `.nii/.nii.gz/.mha/.mhd` во время препроцессинга:

```bash
uv sync --extra preprocess
```

## Пути

```bash
export DATASET_LOCATION=/absolute/path/to/preprocessed_head_ct
export EXPERIMENT_LOCATION=/absolute/path/to/logs
```

Если переменные не заданы, используются значения из `config/global_config.yml`.

## Препроцессинг

Создайте raw manifest:

```text
patient_id,study_id,path,label
p001,s001,/data/raw/p001.nii.gz,0
p002,s002,/data/raw/p002.nii.gz,0
```

Извлеките нормализованные 3D-патчи:

```bash
uv run python pre-process/process_images_patches.py \
  --raw_manifest /absolute/path/raw_manifest.csv \
  --output_dir "$DATASET_LOCATION" \
  --patch_size 50 \
  --stride 50 \
  --clip_min -100 \
  --clip_max 300
```

Создайте patient-level split:

```bash
uv run python datamodules/select_patients.py \
  --input_manifest "$DATASET_LOCATION/manifest_unsplit.csv" \
  --output_manifest "$DATASET_LOCATION/manifest.csv"
```

Проверьте manifest:

```bash
uv run python datamodules/analyse_patchdataset.py \
  --data_dir "$DATASET_LOCATION" \
  --manifest_name manifest.csv
```

## Быстрая проверка кода

```bash
uv run python -m py_compile \
  train_pretext.py train_latent_gen.py train_cnn_latent.py eval.py eval_cnn_latent.py \
  datamodules/brain.py datamodules/brain_module.py algo/model.py
```

```bash
uv run python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
PY
```

```bash
uv run python train_pretext.py \
  --fast_dev_run True \
  --batch_size 2
```

## Self-Supervised Encoder

```bash
uv run python train_pretext.py \
  --experiment simclr \
  --model_type resnet18 \
  --batch_size 8 \
  --max_epochs 100 \
  --name default
```

Логи сохраняются в:

```text
$EXPERIMENT_LOCATION/pretext/brain/simclr-resnet18/default/version_*/
```

## Gatekeeper: One-Class Anomaly Models

```bash
PRETEXT_RUN=/absolute/path/to/logs/pretext/brain/simclr-resnet18/default/version_0

uv run python train_latent_gen.py \
  --path "$PRETEXT_RUN" \
  --num_epoch 1 \
  --target_specificity 0.95
```

`--target_specificity 0.95` означает, что порог ставится так, чтобы на здоровой validation-выборке проходило примерно 95% нормальных патчей. Остальные 5% являются ожидаемым false reject rate.

Порог сохраняется рядом с каждой one-class моделью:

```text
$PRETEXT_RUN/results_plot_0/GMM 1 Comp/gatekeeper_threshold.yaml
```

Проверка false reject rate на healthy validation:

```bash
uv run python eval.py \
  --path "$PRETEXT_RUN"
```

Inference на новых исследованиях, указанных в `manifest.csv` как `split=test`:

```bash
uv run python predict_gatekeeper.py \
  --path "$PRETEXT_RUN" \
  --model_name "GMM 1 Comp" \
  --output_csv "$EXPERIMENT_LOCATION/gatekeeper_predictions.csv"
```

В выходном CSV:

- `score`: насколько исследование не похоже на норму;
- `threshold`: текущий порог;
- `decision`: `pass` или `reject`.

## Optional: Supervised Binary Classifier

Этот режим нужен только если у вас есть и здоровые, и патологические КТ с метками. Для healthy-only gatekeeper он не является основным.

```bash
uv run python train_cnn_latent.py \
  --batch_size 8 \
  --epochs 50 \
  --lr 0.0001 \
  --wd 0.0001 \
  --output_dir "$EXPERIMENT_LOCATION/head_ct_classifier"
```

Evaluation:

```bash
uv run python eval_cnn_latent.py \
  --checkpoint "$EXPERIMENT_LOCATION/head_ct_classifier/checkpoints/best_model.pt" \
  --output_dir "$EXPERIMENT_LOCATION/head_ct_classifier/eval"
```

## TensorBoard

```bash
uv run tensorboard --logdir "$EXPERIMENT_LOCATION"
```

## Контроль качества

Перед обучением обязательно проверьте:

- у одного `patient_id` есть только один split;
- `train` и `val` содержат только качественно проверенные здоровые исследования;
- нет дубликатов одного исследования в разных split;
- intensity range после препроцессинга примерно `[-1, 1]`;
- выбранный `target_specificity` соответствует допустимой доле ложных отклонений здоровых КТ;
- желательно иметь отдельный размеченный набор патологий только для финальной проверки чувствительности gatekeeper.

Проект: Точка Ясности.
