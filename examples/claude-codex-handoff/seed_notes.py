"""Write the fictional notes for the Claude Code to Codex handoff example."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notes_dir", type=Path, help="new directory for the fictional Markdown notes")
    args = parser.parse_args()
    topics = json.loads(Path(__file__).with_name("seed_notes.json").read_text(encoding="utf-8"))

    args.notes_dir.mkdir(parents=True)
    for index, (topic, detail) in enumerate(topics):
        note = args.notes_dir / f"note-{index:02}.md"
        note.write_text(f"# {topic}\n\nMy {topic} {detail}.\n", encoding="utf-8", newline="\n")
    print(f"Wrote {len(topics)} fictional notes to {args.notes_dir}")


if __name__ == "__main__":
    main()
