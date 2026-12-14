# GigaAM-Dev MLX Q8 для Hex

Независимый форк [Hex v3.8.1](https://github.com/anomalyco/hex/tree/v3.8.1).
Основа — [GigaAM v4](https://huggingface.co/ai-sage/GigaAM-v4) с IT-дообучением
[alesha-pro](https://huggingface.co/alesha-pro/GigaAM-Dev-GGUF), обычная версия GigaAM-Dev.
Мы изменили раскладку весов и реализацию вычислений. Дополнительного обучения не проводили.

## Совместимость

Целевая платформа — Mac на Apple Silicon с Metal, macOS 15 или новее.
Проверено на M4, 16 ГБ, macOS 27.2.1. На этом же Mac проверена библиотека MLX
с минимальной версией macOS 15. Другие чипы и сама macOS 15 пока не проверены.
Собирайте приложение на целевом Mac в нативном окружении arm64.
Веса общие для разных Mac. Версия библиотеки MLX в приложении зависит от системы сборки.
Для Intel, Windows и Linux этот путь исполнения не предусмотрен.

## Сборка

Нужны свежие Xcode Command Line Tools со Swift, стабильный Rust с Cargo,
CMake, Git и uv. Первый запуск скачивает зависимости и веса. Диктовка локальная.

```bash
git clone --branch gigaam-mlx --single-branch https://github.com/nikonovone/hex-gigaam-mlx.git
cd hex-gigaam-mlx
uv run --no-project --python 3.12 --with-requirements macos/gigaam-mlx/requirements.txt bash macos/gigaam-mlx/build.sh
open "target/Hex Test.app"
```

Скрипт сверяет SHA-256 исходного GGUF и [GigaAM.q8](https://huggingface.co/nikonovone/GigaAM-Dev-MLX-Q8),
дважды проверяет распознавание тишины, собирает приложение и проверяет локальную подпись.
Для конвертации из исходного GGUF добавьте `--convert` после `build.sh`.
Этот путь также используется при недоступности готовых весов. Промежуточные файлы
сохраняются в `macos/gigaam-mlx/out/conversion`.

Hex Test использует отдельный идентификатор `anomaly.hex.test` и локальную подпись ad hoc.
Сборка без Apple Intelligence и виртуального микрофона. После пересборки macOS может
повторно запросить разрешения. Разрешите доступ к микрофону и универсальному доступу.
Закройте обычный Hex, если он использует ту же клавишу.

## Включение

Из корня репозитория после запуска Hex Test выполните

```bash
cli="$PWD/target/Hex Test.app/Contents/MacOS/hex"
"$cli" model import --name GigaAM-Dev "$PWD/macos/gigaam-mlx/GigaAM-Dev-Q8_0.gguf"
"$cli" model use custom-058bf20a7e3ad218 --language ru
"$cli" labs on gigaam-mlx
"$cli" settings set dictation_hotkey right-command
"$cli" status
```

Выберите русский язык. В текстовом поле зажмите правый Command, произнесите фразу
и отпустите клавишу. Проверить использование MLX можно по журналу

```bash
"$cli" logs --process -n 100 | grep 'GigaAM MLX inference complete (native)'
```

Для возврата на GGUF выполните `"$cli" labs off gigaam-mlx`.
Флаг по умолчанию выключен. Для модели 10K, других GGUF, запросов с временными
метками и при ошибке загрузки MLX сохраняется обычный движок Hex.

## Устройство и проверка

Встроенный движок загружает файл GigaAM.q8 через mmap. Таблица weights.inc
задаёт смещения тензоров и содержит код ядра q8.metal. Для 133 матриц сохранены
знаковые Q8 и масштабы FP16 исходных блоков. Декодер RNNT использует Accelerate.
Python нужен при сборке. Во время диктовки MLX работает внутри процесса Hex.
Кэш очищается через 2 секунды, веса MLX выгружаются через 180 секунд простоя.

Для проверки своей записи используйте из этой папки `out/check sample.bin`.
Формат — моно PCM float32 little-endian, 16 кГц, до 30 секунд, без заголовка.
Утилита дважды загружает модель и выводит оба результата.

Медиана задержки локального API на десяти разных синтетических фразах

| M4, 16 ГБ | GGUF в Hex 3.8.1 | MLX Q8 в форке |
| --- | ---: | ---: |
| После прогрева | 60,1 мс | 39,9 мс |

Два прогрева, чередование порядка движков, пауза 650 мс между парами.
Запись, вставка и холодный старт в замер не входят. На 25 тестовых входах
ответы нативного движка совпали с предыдущей реализацией MLX Q8.
WER относительно GGUF не измеряли. [Лицензии исходных компонентов](licenses).
