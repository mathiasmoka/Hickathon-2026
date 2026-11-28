"""Collect figures + captions + data tables into a self-contained HTML report (and PNG files)."""
from __future__ import annotations

import base64
import html
import io
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from . import config as C

CSS = f"""
:root {{ --surface:{C.INK['surface']}; --ink:{C.INK['primary']}; --ink2:{C.INK['secondary']};
        --muted:{C.INK['muted']}; --grid:{C.INK['grid']}; }}
body {{ margin:0; background:#f9f9f7; color:var(--ink);
       font-family:system-ui,-apple-system,"Segoe UI",sans-serif; line-height:1.5; }}
main {{ max-width:1100px; margin:0 auto; padding:24px 16px 64px; }}
h1 {{ font-size:26px; margin:8px 0 4px; }} h2 {{ font-size:18px; margin:40px 0 8px; }}
.lead {{ color:var(--ink2); margin:0 0 24px; }}
section {{ background:var(--surface); border:1px solid rgba(11,11,11,.08); border-radius:10px;
          padding:16px; margin:16px 0; }}
img {{ width:100%; height:auto; display:block; }}
.caption {{ color:var(--ink2); font-size:14px; margin:8px 0 0; }}
details {{ margin-top:8px; }} summary {{ cursor:pointer; color:var(--muted); font-size:13px; }}
.table-wrap {{ overflow-x:auto; }}
table {{ border-collapse:collapse; font-size:12px; font-variant-numeric:tabular-nums; margin-top:8px; }}
th, td {{ padding:4px 8px; border-bottom:1px solid var(--grid); text-align:right; white-space:nowrap; }}
th:first-child, td:first-child {{ text-align:left; }}
nav a {{ color:var(--ink2); margin-right:12px; font-size:14px; }}
"""


class Report:
    def __init__(self, title: str, lead: str, out_dir: Path):
        self.title, self.lead = title, lead
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.blocks: list[str] = []
        self.toc: list[tuple[str, str]] = []

    def heading(self, text: str) -> None:
        anchor = f"s{len(self.toc)}"
        self.toc.append((anchor, text))
        self.blocks.append(f'<h2 id="{anchor}">{html.escape(text)}</h2>')

    def text(self, paragraph: str) -> None:
        self.blocks.append(f"<p>{html.escape(paragraph)}</p>")

    def table(self, df: pd.DataFrame, caption: str = "") -> None:
        cap = f'<p class="caption">{html.escape(caption)}</p>' if caption else ""
        self.blocks.append(f'<section><div class="table-wrap">{df.to_html(border=0)}</div>{cap}</section>')

    def figure(self, name: str, fig, caption: str = "", data: pd.DataFrame | None = None) -> None:
        """Save the PNG, embed it, and attach the underlying numbers as a collapsible table."""
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        fig.savefig(self.out_dir / f"{name}.png", bbox_inches="tight")
        plt.close(fig)
        img = base64.b64encode(buf.getvalue()).decode()
        parts = [f'<section><img alt="{html.escape(name)}" src="data:image/png;base64,{img}">']
        if caption:
            parts.append(f'<p class="caption">{html.escape(caption)}</p>')
        if data is not None:
            data.to_csv(self.out_dir / f"{name}.csv")
            parts.append(f'<details><summary>Data table</summary><div class="table-wrap">'
                         f'{data.head(60).to_html(border=0)}</div></details>')
        parts.append("</section>")
        self.blocks.append("".join(parts))

    def save(self, filename: str = "index.html") -> Path:
        nav = "".join(f'<a href="#{a}">{html.escape(t)}</a>' for a, t in self.toc)
        page = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
                f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
                f"<title>{html.escape(self.title)}</title><style>{CSS}</style></head><body><main>"
                f"<h1>{html.escape(self.title)}</h1><p class='lead'>{html.escape(self.lead)} · "
                f"generated {datetime.now():%Y-%m-%d %H:%M}</p><nav>{nav}</nav>"
                + "".join(self.blocks) + "</main></body></html>")
        path = self.out_dir / filename
        path.write_text(page, encoding="utf-8")
        print(f"[report] {path}")
        return path
