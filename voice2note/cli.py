"""Командная строка Voice2Note: аудиозаметки в структурированный Markdown."""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel

from .core import (
    AUDIO_EXTS,
    SKIP_SUFFIXES,
    create_local_client,
    diarize_segments,
    is_audio_file,
    save_note,
    save_subtitles,
    structure,
    transcribe,
    transcript_text,
    wait_until_stable,
)

app = typer.Typer(
    add_completion=False,
    help="Voice2Note: локальная транскрипция голосовых заметок в Markdown.",
)
console = Console()
DEFAULT_NOTES_DIR = Path.home() / "Documents" / "VoiceNotes"
DEFAULT_WATCH_DIR = Path.home() / "VoiceMemos"
DEFAULT_WHISPER_MODEL = "small"
DEFAULT_LLM_MODEL = "llama3.2:3b"
SUBTITLE_FORMATS = {"none", "srt", "vtt", "both"}


def _validate_subtitle_format(value: str) -> None:
    if value.lower() not in SUBTITLE_FORMATS:
        raise typer.BadParameter("Используйте --subtitles none|srt|vtt|both")


def _process_file(
    audio: Path,
    notes_dir: Path,
    client,
    llm_model: str,
    whisper_model: str,
    audio_language: str | None,
    note_language: str,
    subtitle_format: str = "none",
    diarize: bool = False,
) -> Path | None:
    if not audio.is_file():
        raise ValueError(f"Не найден аудиофайл: {audio}")
    if not is_audio_file(audio):
        supported = ", ".join(sorted(AUDIO_EXTS))
        raise ValueError(f"Неподдерживаемый формат {audio.suffix!r}. Поддерживаются: {supported}")
    if not wait_until_stable(audio):
        console.print(f"[yellow]Файл ещё копируется или недоступен; пропускаю: {audio.name}[/yellow]")
        return None

    with console.status(f"Транскрибирую локально [cyan]{audio.name}[/cyan] ({whisper_model})…"):
        segments, detected_language = transcribe(audio, whisper_model, audio_language)
    if not segments:
        console.print(f"[yellow]Речь не обнаружена: {audio.name}[/yellow]")
        return None
    if diarize:
        with console.status("Различаю говорящих локальной моделью pyannote…"):
            segments = diarize_segments(audio, segments)

    console.print(f"[dim]Распознано сегментов: {len(segments)}; язык аудио: {detected_language}[/dim]")
    with console.status(f"Структурирую локальной моделью [cyan]{llm_model}[/cyan]…"):
        draft = structure(transcript_text(segments), client, llm_model, note_language)
    output = save_note(draft, segments, audio, notes_dir, whisper_model, llm_model)
    captions = save_subtitles(segments, output, subtitle_format)
    caption_text = "" if not captions else "\nСубтитры: " + ", ".join(str(path) for path in captions)
    console.print(Panel.fit(f"[bold]{draft.title}[/bold]\nСохранено: [cyan]{output}[/cyan]{caption_text}", title="Voice2Note", border_style="green"))
    return output


def _handle_error(exc: Exception) -> None:
    console.print(f"[red]Ошибка:[/red] {exc}")
    raise typer.Exit(code=1) from exc


@app.command("file")
def file_command(
    audio: Path = typer.Argument(..., exists=True, file_okay=True, dir_okay=False, help="Аудиофайл голосовой заметки"),
    notes_dir: Path = typer.Option(DEFAULT_NOTES_DIR, "--notes", "-o", help="Папка для Markdown-заметок"),
    whisper: str = typer.Option(DEFAULT_WHISPER_MODEL, "--whisper", "-w", help="Модель faster-whisper: tiny/base/small/medium/large-v3"),
    model: str = typer.Option(DEFAULT_LLM_MODEL, "--model", "-m", help="Локальная модель Ollama для структуры заметки"),
    audio_lang: str | None = typer.Option(None, "--audio-lang", help="Язык речи (автоопределение, если не задан)"),
    lang: str = typer.Option("ru", "--lang", "-l", help="Язык итоговой заметки"),
    subtitles: str = typer.Option("none", "--subtitles", help="Экспорт таймкодированной транскрипции: none/srt/vtt/both"),
    diarize: bool = typer.Option(False, "--diarize/--no-diarize", help="Добавить метки говорящих (требуются веса Community-1)"),
    base_url: str | None = typer.Option(None, "--base-url", help="Только локальный OpenAI-compatible endpoint; по умолчанию Ollama"),
    api_key: str | None = typer.Option(None, "--api-key", help="Лучше задать OLLAMA_API_KEY в окружении"),
) -> None:
    """Обработать один аудиофайл и сохранить заметку Markdown."""
    try:
        _validate_subtitle_format(subtitles)
        client = create_local_client(base_url, api_key)
        _process_file(audio, notes_dir, client, model, whisper, audio_lang, lang, subtitles, diarize)
    except typer.BadParameter as exc:
        _handle_error(exc)
    except (ValueError, RuntimeError, OSError) as exc:
        _handle_error(exc)
    except Exception as exc:
        _handle_error(RuntimeError(f"Не удалось обработать файл. Проверьте Ollama и модели; подробность: {exc}"))


@app.command()
def batch(
    directory: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True, help="Папка с аудиозаписями"),
    recursive: bool = typer.Option(False, "--recursive/--no-recursive", help="Искать аудиофайлы во вложенных папках"),
    notes_dir: Path = typer.Option(DEFAULT_NOTES_DIR, "--notes", "-o", help="Папка для Markdown-заметок"),
    whisper: str = typer.Option(DEFAULT_WHISPER_MODEL, "--whisper", "-w"),
    model: str = typer.Option(DEFAULT_LLM_MODEL, "--model", "-m"),
    audio_lang: str | None = typer.Option(None, "--audio-lang"),
    lang: str = typer.Option("ru", "--lang", "-l"),
    subtitles: str = typer.Option("none", "--subtitles", help="Экспорт транскрипции: none/srt/vtt/both"),
    diarize: bool = typer.Option(False, "--diarize/--no-diarize", help="Добавить метки говорящих (требуются веса Community-1)"),
    base_url: str | None = typer.Option(None, "--base-url"),
    api_key: str | None = typer.Option(None, "--api-key"),
) -> None:
    """Обработать все аудиофайлы из папки; --recursive включает подпапки."""
    try:
        _validate_subtitle_format(subtitles)
    except typer.BadParameter as exc:
        _handle_error(exc)

    candidates = directory.rglob("*") if recursive else directory.iterdir()
    audio_files = sorted(path for path in candidates if path.is_file() and is_audio_file(path))
    if not audio_files:
        console.print(f"[yellow]Аудиофайлы не найдены в {directory}[/yellow]")
        return
    try:
        client = create_local_client(base_url, api_key)
    except ValueError as exc:
        _handle_error(exc)

    completed = skipped = failed = 0
    for audio in audio_files:
        try:
            result = _process_file(audio, notes_dir, client, model, whisper, audio_lang, lang, subtitles, diarize)
        except Exception as exc:
            failed += 1
            console.print(f"[red]Не удалось обработать {audio.name}:[/red] {exc}")
        else:
            if result is None:
                skipped += 1
            else:
                completed += 1
    console.print(f"\nГотово: {completed}; пропущено: {skipped}; ошибок: {failed}.")
    if failed:
        raise typer.Exit(code=1)


@app.command()
def watch(
    watch_dir: Path = typer.Option(DEFAULT_WATCH_DIR, "--dir", "-d", help="Папка, куда синхронизируются аудиозаметки"),
    notes_dir: Path = typer.Option(DEFAULT_NOTES_DIR, "--notes", "-o", help="Папка для готовых Markdown-заметок"),
    recursive: bool = typer.Option(False, "--recursive/--no-recursive", help="Следить также за вложенными папками"),
    whisper: str = typer.Option(DEFAULT_WHISPER_MODEL, "--whisper", "-w"),
    model: str = typer.Option(DEFAULT_LLM_MODEL, "--model", "-m"),
    audio_lang: str | None = typer.Option(None, "--audio-lang"),
    lang: str = typer.Option("ru", "--lang", "-l"),
    subtitles: str = typer.Option("none", "--subtitles", help="Экспорт таймкодированной транскрипции: none/srt/vtt/both"),
    diarize: bool = typer.Option(False, "--diarize/--no-diarize", help="Добавить метки говорящих (требуются веса Community-1)"),
    base_url: str | None = typer.Option(None, "--base-url", help="Только локальный endpoint; по умолчанию Ollama"),
    api_key: str | None = typer.Option(None, "--api-key", help="Лучше задать OLLAMA_API_KEY в окружении"),
) -> None:
    """Следить за папкой: новый аудиофайл автоматически превращается в заметку."""
    try:
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer
    except ImportError as exc:
        _handle_error(RuntimeError("Для watch установите watchdog: python -m pip install 'voice2note[watch]'"))
        raise AssertionError from exc

    try:
        _validate_subtitle_format(subtitles)
        client = create_local_client(base_url, api_key)
    except (ValueError, typer.BadParameter) as exc:
        _handle_error(exc)

    watch_dir.mkdir(parents=True, exist_ok=True)
    notes_dir.mkdir(parents=True, exist_ok=True)
    work: queue.Queue[Path | None] = queue.Queue()
    scheduled: set[Path] = set()
    scheduled_lock = threading.Lock()

    class Handler(FileSystemEventHandler):
        def enqueue(self, raw_path: str) -> None:
            path = Path(raw_path)
            if path.name.lower().endswith(SKIP_SUFFIXES) or path.suffix.lower() not in AUDIO_EXTS:
                return
            with scheduled_lock:
                if path in scheduled:
                    return
                scheduled.add(path)
            work.put(path)

        def on_created(self, event) -> None:
            if not event.is_directory:
                self.enqueue(event.src_path)

        def on_moved(self, event) -> None:
            if not event.is_directory:
                self.enqueue(event.dest_path)

    def worker() -> None:
        while True:
            audio = work.get()
            try:
                if audio is None:
                    return
                try:
                    _process_file(audio, notes_dir, client, model, whisper, audio_lang, lang, subtitles, diarize)
                except Exception as exc:
                    console.print(f"[red]Не удалось обработать {audio.name}:[/red] {exc}")
            finally:
                work.task_done()

    worker_thread = threading.Thread(target=worker, name="voice2note-worker", daemon=True)
    observer = Observer()
    observer.schedule(Handler(), str(watch_dir), recursive=recursive)
    worker_thread.start()
    observer.start()
    console.print(Panel.fit(
        f"Слежу за: [cyan]{watch_dir}[/cyan]\nЗаметки: [cyan]{notes_dir}[/cyan]\n"
        "Добавьте аудиофайл; остановка — Ctrl+C.",
        title="Voice2Note", border_style="cyan",
    ))
    try:
        while observer.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        console.print("\nОстанавливаю наблюдение…")
    finally:
        observer.stop()
        observer.join()
        work.put(None)
        worker_thread.join()


if __name__ == "__main__":
    app()
