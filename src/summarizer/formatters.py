"""Render a SummaryResult as Markdown or JSON."""

import json

from src.providers.base import SummaryResult


class MarkdownFormatter:
    def format(self, result: SummaryResult) -> str:
        lines = [
            "## Executive Summary",
            "",
            result.executive_summary.strip(),
            "",
            "## Timestamps",
            "",
        ]
        if result.timestamps:
            for entry in result.timestamps:
                lines.append(f"- [{entry.time}] {entry.description}")
        else:
            lines.append("- No timestamps available.")

        lines.extend(["", "## Key Conclusions", ""])
        for index, conclusion in enumerate(result.conclusions, start=1):
            lines.append(f"{index}. {conclusion}")
        return "\n".join(lines) + "\n"


class JsonFormatter:
    def format(self, result: SummaryResult) -> str:
        payload = {
            "executive_summary": result.executive_summary,
            "timestamps": [
                {"time": entry.time, "description": entry.description}
                for entry in result.timestamps
            ],
            "conclusions": list(result.conclusions),
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)
