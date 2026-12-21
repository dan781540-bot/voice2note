# Voice2Note

**Голосовые заметки → структурированный Markdown. Локальная транскрипция через faster-whisper и структурирование через Ollama.**

Запишите памятку на телефоне, синхронизируйте аудиофайл на компьютер и обработайте его командой `file` либо настройте папку `watch`. На выходе — заголовок, краткое содержание, основные пункты, список задач, теги и полная транскрипция с таймкодами.

> Voice2Note — локальный инструмент, а не облачный сервис. Аудио обрабатывается локально; текст заметки отправляется только на настроенный loopback endpoint Ollama. Первый запуск faster-whisper или diarization может скачать веса моделей, но не отправляет вашу запись в облако. Для скачивания Community-1 нужны принятые условия модели на Hugging Face и токен `HF_TOKEN`; после получения весов diarization выполняется на этом компьютере. Анонимные метрики pyannote выключены Voice2Note по умолчанию (`PYANNOTE_METRICS_ENABLED=0`), но их можно явно включить в окружении.

## Возможности

- Локальная транскрипция аудиофайлов через `faster-whisper` с автоматическим определением языка или явным `--audio-lang`.
- Структурирование транскрипта локальной OpenAI-compatible моделью, обычно Ollama: заголовок, summary, key points, задачи и теги.
- Полный транскрипт с таймкодами сохраняется в Markdown вместе с заметкой.
- Обработка одного файла (`file`), всех файлов в папке (`batch`) и автоматическая обработка новых файлов (`watch`); оба folder-режима умеют обходить подпапки.
- Экспорт таймкодированной расшифровки в `.srt` и/или `.vtt` для видеоредакторов и медиаплееров.
- Опциональное различение говорящих через локальную Community-1 из `pyannote.audio`; метки Speaker 1, Speaker 2 и т. д. добавляются в транскрипт и субтитры.
- Большие транскрипты отправляются модели в перекрывающихся фрагментах; затем локальная модель объединяет черновики. Размер транскрипта ограничен 100 000 символов.
- Выходные имена заметок безопасны, повторяющиеся названия не перезаписывают предыдущие файлы, Markdown записывается атомарно.

## Установка

Требуется Python 3.10 или новее, а для структурирования — установленная локально [Ollama](https://ollama.com/).

Из исходного каталога проекта установите все функции:

```bash
python -m pip install -e ".[all]"
ollama pull llama3.2:3b
```

`all` устанавливает и pyannote.audio. Если diarization не нужна, установите только `.[asr,watch]` — тогда тяжёлые зависимости PyTorch/pyannote не потребуются.

`faster-whisper` скачает выбранные веса Whisper при первом запуске. Для первой проверки можно выбрать небольшую модель `tiny` или `base`; `small` обычно даёт лучший баланс скорости и качества. Для CPU-транскрипции установка и первый запуск модели могут занять время.

Можно установить только нужные extras:

```bash
python -m pip install -e ".[asr]"    # faster-whisper
python -m pip install -e ".[watch]"  # watchdog для команды watch
python -m pip install -e ".[diarization]"  # pyannote.audio для speaker diarization
```

Основные зависимости CLI устанавливаются и без extras, но обработке аудио нужен `asr`, а мониторингу папки — `watch`.

## Быстрый старт: один файл

```bash
voice2note file memo.m4a --audio-lang ru --lang ru
```

По умолчанию заметки появляются в `~/Documents/VoiceNotes`. Путь, модели и язык можно задать явно:

```bash
voice2note file memo.m4a \
  --notes ~/Notes/Voice \
  --whisper small \
  --model llama3.2:3b \
  --audio-lang ru \
  --lang ru
```

Если `--audio-lang` пропущен, язык аудио определяет Whisper. `--lang` задаёт язык итоговой заметки; по умолчанию — русский.

Чтобы сохранить субтитры рядом с заметкой, используйте `--subtitles srt`, `--subtitles vtt` или `--subtitles both`:

```bash
voice2note file memo.m4a --audio-lang ru --lang ru --subtitles both
```

Добавьте `--diarize`, чтобы определить говорящих в записи:

```bash
python -m pip install -e ".[diarization]"
# Для декодирования аудио зависимости pyannote.audio/torchcodec нужен ffmpeg.
# В Hugging Face примите условия pyannote/speaker-diarization-community-1,
# затем задайте токен с доступом к модели:
export HF_TOKEN="hf_..."
voice2note file memo.m4a --audio-lang ru --diarize --subtitles both
```

Флаг доступен командам `file`, `batch` и `watch`; без него стандартное поведение не меняется. Первоначальная загрузка весов требует интернета, принятия условий модели и Hugging Face access token. Если веса уже находятся в локальном кэше, обработка выполняется локально; результат обозначает только относительные роли в конкретной записи и не устанавливает личность или постоянный голосовой профиль человека. Модель Community-1 опубликована под лицензией [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Пакетная обработка

Обработать все аудиозаписи из одной папки:

```bash
voice2note batch ~/VoiceMemos --notes ~/Documents/VoiceNotes --subtitles srt
```

По умолчанию сканируется только сама папка. Добавьте `--recursive`, чтобы включить подпапки. Неподдерживаемые файлы пропускаются; ошибки отдельных записей отображаются в итоговой сводке, а остальные файлы продолжают обрабатываться.

## Автоматический режим

Настройте синхронизацию голосовых записей телефона в локальную папку, например с помощью USB, Syncthing или iCloud Drive. Запустите:

```bash
voice2note watch --dir ~/VoiceMemos --notes ~/Documents/VoiceNotes --lang ru --recursive --subtitles both
```

Папка будет создана, если её ещё нет. Новые поддерживаемые аудиофайлы обрабатываются после окончания копирования. Для остановки нажмите `Ctrl+C`.

Поддерживаются `.mp3`, `.wav`, `.m4a`, `.ogg`, `.flac`, `.webm`, `.aac` и `.opus`. Временные расширения синхронизации вроде `.part`, `.tmp` и `.crdownload` пропускаются.

## Локальный Ollama endpoint

По умолчанию используется `http://localhost:11434/v1`. Endpoint можно переопределить через `--base-url` или `OLLAMA_BASE_URL`, но программа принимает только `localhost` и loopback IP-адреса. Нелокальные адреса отклоняются; флага для отправки транскрипта удалённому провайдеру нет. API-ключ можно задать через `OLLAMA_API_KEY` или `--api-key`; предпочитайте переменную окружения, чтобы ключ не попал в историю команд.

Ограничение по hostname не может определить, настроен ли локальный прокси или сам Ollama на пересылку данных дальше. Проверьте конфигурацию локальных сервисов, если требуется строгая изоляция.

## Использование как Python-библиотеки

```python
from pathlib import Path

from voice2note import create_local_client, save_note, structure, transcribe, transcript_text

segments, audio_language = transcribe(Path("memo.m4a"), model_size="small", language="ru")
client = create_local_client()  # localhost only
note = structure(transcript_text(segments), client, model="llama3.2:3b", language="Russian")
output = save_note(
    note,
    segments,
    src_audio=Path("memo.m4a"),
    notes_dir=Path.home() / "Documents" / "VoiceNotes",
    whisper_model="small",
    llm_model="llama3.2:3b",
)
print(audio_language, output)
```

## Формат результата

Markdown-файл включает YAML frontmatter (`title`, дата, имя источника, модели и теги), summary, пункты, незаполненные чекбоксы задач и полную транскрипцию с таймкодами. Если включена diarization, перед текстом соответствующего сегмента указывается `Speaker N`; эти же метки попадают в SRT/VTT. Имена Speaker N назначаются только внутри отдельной записи. Если одинаковые заметки уже существуют, Voice2Note создаёт файл с суффиксом `_2`, `_3` и так далее, не перезаписывая их.

Опциональные `.srt` и `.vtt` создаются рядом с Markdown и используют границы сегментов faster-whisper. Если модель не вернула конец сегмента, он оценивается по началу следующего сегмента или короткой длительности по умолчанию.

Модели могут ошибаться, неверно распознать речь или придумать задачу при структурировании. Проверяйте имена, числа, сроки и чек-листы перед использованием.

## Разработка и тесты

```bash
python -m pip install -e ".[all]"
python -m unittest discover -s tests -v
voice2note --help
voice2note file --help
voice2note batch --help
voice2note watch --help
```

Тесты используют подставные Whisper/LLM ответы и не требуют загрузки моделей или реальных аудиозаписей.

## Лицензия

MIT. См. [LICENSE](LICENSE).
