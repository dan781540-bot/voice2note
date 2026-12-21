from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from typer.testing import CliRunner

from voice2note import NoteDraft, Segment, core
from voice2note import cli


class CoreTests(unittest.TestCase):
    def test_timestamped_transcript_formats_hours_and_minutes(self) -> None:
        self.assertEqual(core.transcript_text([Segment(4.9, "hello"), Segment(3661, "later")]), "[00:04] hello\n[01:01:01] later")

    def test_subtitle_exports_preserve_millisecond_timestamps(self) -> None:
        segments = [Segment(0.3, "first cue", 1.25), Segment(61.5, "second cue", 63.0)]
        srt = core.subtitles_text(segments, "srt")
        vtt = core.subtitles_text(segments, "vtt")
        self.assertIn("00:00:00,300 --> 00:00:01,250", srt)
        self.assertIn("00:01:01,500 --> 00:01:03,000", srt)
        self.assertTrue(vtt.startswith("WEBVTT\n\n"))
        self.assertIn("00:00:00.300 --> 00:00:01.250", vtt)

    def test_wait_until_stable_accepts_nonempty_unchanged_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "memo.wav"
            path.write_bytes(b"audio")
            self.assertTrue(core.wait_until_stable(path, checks=2, interval=0.001, timeout=1))

    def test_audio_extensions_and_temporary_suffixes(self) -> None:
        self.assertTrue(core.is_audio_file(Path("memo.M4A")))
        self.assertFalse(core.is_audio_file(Path("memo.m4a.part")))
        self.assertFalse(core.is_audio_file(Path("notes.txt")))

    def test_transcribe_uses_local_whisper_model(self) -> None:
        model = Mock()
        model.transcribe.return_value = (
            [SimpleNamespace(start=1.25, text="  распознанная речь  ")],
            SimpleNamespace(language="ru"),
        )
        fake_whisper = ModuleType("faster_whisper")
        fake_whisper.WhisperModel = Mock(return_value=model)  # type: ignore[attr-defined]
        with patch.dict("sys.modules", {"faster_whisper": fake_whisper}):
            segments, language = core.transcribe(Path("memo.wav"), model_size="base", language="ru")
        fake_whisper.WhisperModel.assert_called_once_with("base", device="auto", compute_type="auto")  # type: ignore[attr-defined]
        model.transcribe.assert_called_once_with("memo.wav", language="ru", vad_filter=True)
        self.assertEqual(segments, [Segment(1.25, "распознанная речь")])
        self.assertEqual(language, "ru")

    def test_diarization_matches_speaker_turns_to_segments_by_overlap(self) -> None:
        segments = [
            Segment(0.2, "первая фраза", 1.1),
            Segment(1.2, "вторая фраза", 2.2),
            Segment(3.0, "третья фраза"),  # missing end is handled without failing
            Segment(8.0, "без совпадающего интервала", 8.5),
        ]
        annotation = [
            (SimpleNamespace(start=0.0, end=1.0), "speaker_0"),
            (SimpleNamespace(start=1.0, end=2.5), "speaker_1"),
            (SimpleNamespace(start=2.8, end=4.0), "speaker_0"),
        ]
        pipeline = Mock(return_value=SimpleNamespace(exclusive_speaker_diarization=annotation))

        result = core.diarize_segments(Path("memo.wav"), segments, pipeline=pipeline)

        pipeline.assert_called_once_with("memo.wav")
        self.assertEqual([item.speaker for item in result], ["Speaker 1", "Speaker 2", "Speaker 1", None])
        self.assertIn("[00:00] Speaker 1: первая фраза", core.transcript_text(result))
        self.assertIn("Speaker 2: вторая фраза", core.subtitles_text(result, "srt"))

    def test_diarization_uses_regular_annotation_if_exclusive_is_unavailable(self) -> None:
        annotation = [(SimpleNamespace(start=0.0, end=2.0), "speaker_5")]
        output = SimpleNamespace(exclusive_speaker_diarization=None, speaker_diarization=annotation)
        result = core.diarize_segments(
            Path("memo.wav"), [Segment(0.1, "hello", 0.8)], pipeline=Mock(return_value=output)
        )
        self.assertEqual(result[0].speaker, "Speaker 1")

    def test_diarization_loads_community_pipeline_with_huggingface_token(self) -> None:
        annotation = [(SimpleNamespace(start=0.0, end=2.0), "speaker_0")]
        inference = Mock(return_value=SimpleNamespace(speaker_diarization=annotation))
        fake_package = ModuleType("pyannote")
        fake_package.__path__ = []  # type: ignore[attr-defined]
        fake_audio = ModuleType("pyannote.audio")
        fake_audio.Pipeline = Mock()  # type: ignore[attr-defined]
        fake_audio.Pipeline.from_pretrained.return_value = inference  # type: ignore[attr-defined]
        with (
            patch.dict("sys.modules", {"pyannote": fake_package, "pyannote.audio": fake_audio}),
            patch.dict("os.environ", {"HF_TOKEN": "test-token"}),
        ):
            result = core.diarize_segments(Path("memo.wav"), [Segment(0.1, "hello", 0.8)])
        fake_audio.Pipeline.from_pretrained.assert_called_once_with(  # type: ignore[attr-defined]
            "pyannote/speaker-diarization-community-1", token="test-token"
        )
        inference.assert_called_once_with("memo.wav")
        self.assertEqual(result[0].speaker, "Speaker 1")

    def test_local_client_refuses_non_loopback_endpoints(self) -> None:
        with patch.object(core, "OpenAI") as openai:
            with self.assertRaisesRegex(ValueError, "локальные"):
                core.create_local_client("https://provider.example/v1", "test")
            openai.assert_not_called()
            core.create_local_client("http://127.0.0.1:11434/v1", "local")
            openai.assert_called_once()

    def test_note_save_contains_frontmatter_tasks_and_complete_transcript(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / 'memo "planning".m4a'
            audio.write_bytes(b"audio")
            draft = NoteDraft(
                title='План "на неделю"',
                summary="Обсудили план.",
                key_points=["Согласовать список"],
                tasks=["Позвонить подрядчику"],
                tags=["планы", "team-work"],
            )
            segments = [Segment(0, "Первый фрагмент"), Segment(61, "Цитата с ``` внутри")]
            output = core.save_note(draft, segments, audio, root / "notes", "small", "llama3.2:3b")
            text = output.read_text(encoding="utf-8")
            self.assertIn('title: "План \\"на неделю\\""', text)
            self.assertIn("tags: [\"планы\", \"team-work\"]", text)
            self.assertIn("- [ ] Позвонить подрядчику", text)
            self.assertIn("[01:01] Цитата с ``` внутри", text)
            self.assertIn("````text", text)
            self.assertNotIn(".tmp", " ".join(path.name for path in (root / "notes").iterdir()))

    def test_duplicate_title_uses_unique_filename(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / "memo.wav"
            audio.write_bytes(b"audio")
            draft = NoteDraft("Same title", "Summary")
            first = core.save_note(draft, [Segment(0, "one")], audio, root / "notes", "small", "local")
            second = core.save_note(draft, [Segment(0, "two")], audio, root / "notes", "small", "local")
            self.assertNotEqual(first, second)
            self.assertTrue(second.stem.endswith("_2"))

    def test_structure_scans_late_transcript_chunks_and_merges(self) -> None:
        late_marker = "LATE_TRANSCRIPT_MARKER: order the replacement filter next week"
        transcript = ("neutral meeting notes " * 500) + late_marker
        self.assertGreater(transcript.index("LATE_TRANSCRIPT_MARKER"), core.STRUCTURE_CHUNK_CHARS)
        payload = json.dumps({
            "title": "Meeting notes",
            "summary": "A meeting was recorded.",
            "key_points": ["The filter needs replacement"],
            "tasks": ["Order the replacement filter"],
            "tags": ["meeting", "work"],
        })
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=payload))]
        )

        result = core.structure(transcript, client, "local-model", "English")

        prompts = [call.kwargs["messages"][1]["content"] for call in client.chat.completions.create.call_args_list]
        self.assertGreaterEqual(len(prompts), 3)  # 2 transcript windows and one merge request
        self.assertTrue(any("LATE_TRANSCRIPT_MARKER" in prompt for prompt in prompts))
        self.assertEqual(result.title, "Meeting notes")
        self.assertIn("Order the replacement filter", result.tasks)

    def test_structure_rejects_oversized_transcript_without_model_call(self) -> None:
        client = Mock()
        with self.assertRaisesRegex(ValueError, "превышает лимит"):
            core.structure("x" * (core.MAX_TRANSCRIPT_CHARS + 1), client, "local", "ru")
        client.chat.completions.create.assert_not_called()

    def test_invalid_model_json_is_rejected(self) -> None:
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="not json"))]
        )
        with self.assertRaisesRegex(ValueError, "некорректный JSON"):
            core.structure("some transcript", client, "local", "ru")


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_help_for_root_and_commands(self) -> None:
        for args in ([], ["file", "--help"], ["watch", "--help"]):
            result = self.runner.invoke(cli.app, args or ["--help"])
            self.assertEqual(result.exit_code, 0, result.output)

    def test_file_command_processes_audio_to_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / "memo.wav"
            audio.write_bytes(b"mock audio")
            client = Mock()
            with (
                patch.object(cli, "create_local_client", return_value=client),
                patch.object(cli, "wait_until_stable", return_value=True),
                patch.object(cli, "transcribe", return_value=([Segment(0, "Проверить смету")], "ru")),
                patch.object(cli, "structure", return_value=NoteDraft("Проверка сметы", "Нужно проверить смету.", tasks=["Проверить смету"])),
            ):
                result = self.runner.invoke(cli.app, [
                    "file", str(audio), "--notes", str(root / "out"), "--base-url", "http://localhost:11434/v1", "--subtitles", "both"
                ])
            self.assertEqual(result.exit_code, 0, result.output)
            notes = list((root / "out").glob("*.md"))
            self.assertEqual(len(notes), 1)
            self.assertIn("- [ ] Проверить смету", notes[0].read_text(encoding="utf-8"))
            self.assertTrue(notes[0].with_suffix(".srt").is_file())
            self.assertTrue(notes[0].with_suffix(".vtt").is_file())

    def test_file_command_can_enable_diarization(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / "memo.wav"
            audio.write_bytes(b"mock audio")
            segments = [Segment(0, "Добрый день", 1.0, "Speaker 1")]
            with (
                patch.object(cli, "create_local_client", return_value=Mock()),
                patch.object(cli, "wait_until_stable", return_value=True),
                patch.object(cli, "transcribe", return_value=([Segment(0, "Добрый день", 1.0)], "ru")),
                patch.object(cli, "diarize_segments", return_value=segments) as diarize,
                patch.object(cli, "structure", return_value=NoteDraft("Разговор", "Заметка.")),
            ):
                result = self.runner.invoke(cli.app, [
                    "file", str(audio), "--notes", str(root / "out"), "--diarize"
                ])
            self.assertEqual(result.exit_code, 0, result.output)
            diarize.assert_called_once()
            note = next((root / "out").glob("*.md")).read_text(encoding="utf-8")
            self.assertIn("Speaker 1: Добрый день", note)

    def test_batch_recursively_processes_supported_audio_and_skips_other_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "top.wav").write_bytes(b"audio")
            nested = root / "nested"
            nested.mkdir()
            (nested / "second.m4a").write_bytes(b"audio")
            (nested / "readme.txt").write_text("not audio", encoding="utf-8")
            client = Mock()

            def fake_process(audio, notes_dir, *_args):
                return notes_dir / f"{audio.stem}.md"

            with (
                patch.object(cli, "create_local_client", return_value=client),
                patch.object(cli, "_process_file", side_effect=fake_process) as process,
            ):
                result = self.runner.invoke(cli.app, ["batch", str(root), "--recursive", "--notes", str(root / "out")])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(process.call_count, 2)
            plain_output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
            self.assertIn("Готово: 2; пропущено: 0; ошибок: 0", plain_output)

    def test_file_command_rejects_unsupported_audio_extension(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "memo.txt"
            path.write_text("not audio", encoding="utf-8")
            with patch.object(cli, "create_local_client", return_value=Mock()), patch.object(cli, "wait_until_stable", return_value=True):
                result = self.runner.invoke(cli.app, ["file", str(path), "--notes", str(root / "out")])
            self.assertEqual(result.exit_code, 1)
            self.assertIn("Неподдерживаемый формат", result.output)


if __name__ == "__main__":
    unittest.main()
