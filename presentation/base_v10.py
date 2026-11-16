"""Rendering base for the version-10 figures: unified style, tight panel letters
and vector standalone-panel export from the same drawing."""
from __future__ import annotations

from pathlib import Path
import copy, json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject

from .base import RenderBase, display_label, digest
from . import style_v10 as S

PT_PER_MM = 72 / 25.4


class RenderV10(RenderBase):
    """Same inputs and provenance as ``RenderBase``; new style and save logic."""

    def __init__(self, workspace, data_dir=None, font='Arial', font_dir=None):
        super().__init__(workspace, data_dir=data_dir, font=font, font_dir=font_dir)
        plt.rcParams.update(S.rc(self.font))
        self.panel_dir = self.dest / 'panels'

    # -- figure scaffolding -------------------------------------------------
    def figure(self, h, w=180):
        f = plt.figure(figsize=(w / 25.4, h / 25.4), dpi=300)
        f._padding_mm = 0; f._height_mm = h; f._width_mm = w
        f._headings = []; f._panel_texts = {}; f._active_letter = None
        return f

    def heading(self, f, letter, title, x=None, y=None):
        """Record a panel description for provenance; letters are placed by ``finish``."""
        f._headings.append({'letter': letter, 'description': display_label(title)})

    # -- save ---------------------------------------------------------------
    def finish(self, f, groups, allow_raster=False, export_panels=True, label=True, label_position='top'):
        """Place panel letters, save the composite and export standalone panels.

        ``groups``: ordered ``[(letter, [axes/artists])]``. ``label_position`` is
        ``'top'`` (main figures: letter at the top-left corner) or ``'below'``
        (Supplementary convention: letter centred below the panel). Standalone panels are
        cropped from a letter-free copy of the same vector drawing, so their
        geometry and scale are identical to the composite.
        """
        name = Path(self.current['output']).stem
        fid = self.current['id']
        if label and groups:
            boxes = S.label_panels_below(f, groups) if label_position == 'below' else S.label_panels(f, groups)
        else:
            boxes = {}
        f.canvas.draw()
        for t in f.findobj(matplotlib.text.Text):
            if t.get_text() and not getattr(t, '_is_panel_letter', False):
                t.set_text(display_label(t.get_text()))
        f.canvas.draw()
        renderer = f.canvas.get_renderer(); outside = []; sizes = []
        for t in f.findobj(matplotlib.text.Text):
            if not t.get_visible() or not t.get_text():
                continue
            box = t.get_window_extent(renderer); sizes.append(t.get_fontsize())
            if box.x0 < -.5 or box.y0 < -.5 or box.x1 > f.bbox.width + .5 or box.y1 > f.bbox.height + .5:
                outside.append(t.get_text())
        if outside:
            raise ValueError(f'{name}: text exceeds canvas: {outside}')
        files = []
        for suffix in ['pdf', 'png', 'svg']:
            p = self.figdir / f'{name}.{suffix}'
            f.savefig(p, dpi=300 if suffix != 'png' else 300)
            files.append(p)
        n_images = len(list(PdfReader(files[0]).pages[0].images))
        if n_images and not allow_raster:
            raise ValueError(f'{name}: unexpected raster image in vector PDF')
        panel_files = {}
        if export_panels and boxes:
            for t in getattr(f, '_panel_letters', []):
                t.set_visible(False)
            tmp = self.figdir / f'.{name}_nolabels.pdf'
            f.savefig(tmp)
            outdir = self.panel_dir / fid
            outdir.mkdir(parents=True, exist_ok=True)
            reader = PdfReader(tmp)
            for letter, box in boxes.items():
                x0, y0, x1, y1 = box
                pad = 0.8
                rect = RectangleObject([max(x0 - pad, 0) * PT_PER_MM, max(y0 - pad, 0) * PT_PER_MM,
                                        min(x1 + pad, f._width_mm) * PT_PER_MM, min(y1 + pad, f._height_mm) * PT_PER_MM])
                page = copy.deepcopy(reader.pages[0])
                page.mediabox = rect; page.cropbox = rect; page.trimbox = rect
                w = PdfWriter(); w.add_page(page)
                out = outdir / f'{fid}{letter}.pdf'
                with open(out, 'wb') as fh:
                    w.write(fh)
                panel_files[letter] = {'file': str(out.relative_to(self.root)), 'width_mm': round(x1 - x0 + 2 * pad, 2),
                                       'height_mm': round(y1 - y0 + 2 * pad, 2), 'sha256': digest(out)}
            tmp.unlink()
            for t in getattr(f, '_panel_letters', []):
                t.set_visible(True)
        plt.close(f)
        self.outputs.append({'id': fid, 'width_mm': f._width_mm, 'height_mm': f._height_mm, 'font': self.font,
                             'minimum_font_pt': min(sizes) if sizes else None, 'raster_images': n_images,
                             'source_mode': 'redrawn_from_saved_numeric_results',
                             'files': {p.name: digest(p) for p in files}, 'panels': panel_files})
        self.layouts.append({'id': fid, 'headings': f._headings,
                             'panel_boxes_mm': {k: [round(v, 2) for v in b] for k, b in boxes.items()},
                             'all_text_within_canvas': True})
        print(f'Rendered {fid}: {name} ({len(panel_files)} standalone panels)', flush=True)
        return boxes
