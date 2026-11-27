"""OSViewer - quick review of the osteosarcoma MRI dataset in 3D Slicer.

Type a subject id (e.g. ``12`` or ``OS_000012``), pick a study, tick the MRI
series you want to see and the segmentation versions (v0 / v1 / v2) to overlay.
Read-only: nothing is written to disk.

Segmentation versions (same definition as src/user/utils.py):
  v0  last prompt-based segmentation before FINAL   (segmentation_history/history.json)
  v1  FINAL of the annotator                         (segmentation_history/FINAL_*)
  v2  FINAL of the expert review                     (review_correction/FINAL_* or review_redo/FINAL_*)

Segmentation files do not record which image they were drawn on, so they are
matched to images by their grid (size/spacing/physical extent); series on that
grid are tagged ``[seg grid]``. All versions are overlaid in world space on
whatever image you display.
"""

import csv
import glob
import json
import logging
import os
import re

import qt
import slicer
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleWidget,
    ScriptedLoadableModuleLogic,
)

DEFAULT_IMAGE_ROOT = "/Volumes/SanDisk/Osteosarcoma/os_data_tmp/reorg_DCM2NII"
DEFAULT_SEG_ROOT = "/Volumes/SanDisk/Osteosarcoma/OS_seg"
DEFAULT_RESAMPLED_ROOT = "/Volumes/SanDisk/Osteosarcoma/shark_data/shark/OS_seg_resample"
DEFAULT_INCLUDED_CSV = "/Volumes/SanDisk/Osteosarcoma/shark_data/shark/preprocessing/modality/included_images_app.csv"
# (key, label). Resampled masks are per image: <root>/<subject>/<study>/<key>/SEG_<0|1|9>_<image file>
SOURCES = [
    ("native", "Native (as annotated, one grid per study)"),
    ("gau_aff", "Resampled + smoothed (gau_aff, used in experiments)"),
    ("aff_gau", "Resampled (aff_gau; v0/v1 only)"),
    ("nearest", "Resampled (nearest; v0/v1 only)"),
]
# The resampled files are numbered differently from the v0/v1/v2 names above. Checked by Dice against the native masks:
#   SEG_0 == native v1 (annotator FINAL), SEG_1 == native v2 (expert-reviewed),
#   SEG_9 ~ native v0 (prompt-based; inferred, no unsmoothed copy to confirm exactly).
RESAMPLED_INDEX = {"v0": 9, "v1": 0, "v2": 1}
DEFAULT_INFO_CSV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "revision", "out", "subject_table.csv"
)

SETTINGS_PREFIX = "OSViewer/"

VERSIONS = ["v0", "v1", "v2"]
VERSION_TEXT = {
    "v0": "v0  prompt-based (last before FINAL)",
    "v1": "v1  annotator FINAL",
    "v2": "v2  expert-reviewed FINAL",
}
VERSION_COLORS = {"v0": (0.30, 0.47, 0.66), "v1": (0.96, 0.52, 0.09), "v2": (0.33, 0.64, 0.29)}

SLICE_VIEW_NAMES = ["Red", "Green", "Yellow", "Slice4", "Slice5", "Slice6"]
SLICE_VIEW_COLORS = ["#F34A33", "#6EB04B", "#EDD54C", "#8E7CC3", "#4FA3C7", "#C77C4F"]


def _natural_key(text):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


class OSViewer(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = "OSViewer"
        self.parent.categories = ["Examples"]
        self.parent.dependencies = []
        self.parent.contributors = ["Xinyi"]
        self.parent.helpText = (
            "Search an osteosarcoma subject by id, view its MRI series and the v0/v1/v2 "
            "segmentation versions. Read-only."
        )
        self.parent.acknowledgementText = ""


class OSViewerLogic(ScriptedLoadableModuleLogic):
    def __init__(self):
        ScriptedLoadableModuleLogic.__init__(self)
        self.imageRoot = ""
        self.segRoot = ""
        self.resRoot = ""
        self.info = {}  # subject -> row of the info csv
        self.included = {}  # (study, scan number) -> row of included_images_app.csv

    # ---- subjects / studies ------------------------------------------------------
    @staticmethod
    def _subdirs(path):
        try:
            return sorted((d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)) and not d.startswith(".")),
                          key=_natural_key)
        except OSError:
            return []

    def configure(self, imageRoot, segRoot, infoCsv="", resRoot="", includedCsv=""):
        self.imageRoot, self.segRoot, self.resRoot = imageRoot, segRoot, resRoot
        self.included = {}
        if includedCsv and os.path.isfile(includedCsv):
            with open(includedCsv, encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    try:
                        self.included[(row["session"], int(row["scan"]))] = row
                    except (KeyError, ValueError):
                        pass
        self.info = {}
        if infoCsv and os.path.isfile(infoCsv):
            with open(infoCsv, encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    self.info[row.get("Subject", "")] = row
        self.imageSubjects = set(self._subdirs(imageRoot))
        self.segSubjects = set(self._subdirs(segRoot))

    def subjectCodes(self):
        return sorted(self.imageSubjects | self.segSubjects, key=_natural_key)

    def studies(self, code):
        names = set(self._subdirs(os.path.join(self.imageRoot, code))) | set(self._subdirs(os.path.join(self.segRoot, code)))
        return sorted(n for n in names if re.search(r"_\d{8}$", n))  # skips stray folders like segmentation_history

    # ---- images --------------------------------------------------------------------
    @staticmethod
    def describe(filename):
        """Human readable modality / plane guess from a series file name like 301-T1W_TSE_TRA.nii.gz."""
        stem = re.sub(r"\.nii(\.gz)?$", "", filename)
        up = stem.upper()
        plane = next((p for p in ("TRA", "SAG", "COR") if re.search(r"(^|[_\-])%s($|[_\-\d])" % p, up)), "")
        if "LOCALIZER" in up or "SURVEY" in up or "SCOUT" in up:
            kind = "Localizer"
        elif "DWI" in up or "DIFF" in up or "ADC" in up:
            kind = "DWI"
        elif "DYN" in up or "PFF" in up:
            kind = "Dynamic"
        elif re.search(r"T2|STIR|TIRM|PD", up) and "T1" not in up:
            kind = "STIR" if re.search(r"STIR|TIRM", up) else ("PD" if "PD" in up and "T2" not in up else "T2W")
        elif "T1" in up:
            kind = "T1W"
        else:
            kind = "Other"
        extras = []
        if re.search(r"GD|GAD|\+C|_C_|CE", up) and kind in ("T1W", "Dynamic"):
            extras.append("Gd")
        if re.search(r"SPIR|FS|STIR|TIRM|SPAIR", up):
            extras.append("FS")
        return kind + ("+" + "+".join(extras) if extras else ""), plane

    def images(self, code, study):
        base = os.path.join(self.imageRoot, code, study)
        out = []
        for path in sorted(glob.glob(os.path.join(base, "*.nii*")), key=lambda p: _natural_key(os.path.basename(p))):
            name = os.path.basename(path)
            if name.startswith("."):
                continue
            kind, plane = self.describe(name)
            m = re.match(r"(\d+)-", name)
            row = self.included.get((study, int(m.group(1)))) if m and self.included else None
            out.append(dict(name=name, path=path, kind=kind, plane=plane, grid=self.gridInfo(path),
                            included=(row["included"].strip().lower() == "yes") if row else (False if self.included else None),
                            modality=row["modality"] if row else ""))
        return out

    # ---- segmentation versions ----------------------------------------------------------
    def segVersions(self, code, study):
        """{'v0': path, 'v1': path, 'v2': path, ...} for the versions that exist (plus 'v2_kind')."""
        base = os.path.join(self.segRoot, code, study)
        hist = os.path.join(base, "segmentation_history")
        out = {}
        v0 = self._v0(hist, code)
        if v0:
            out["v0"] = v0
        finals = sorted(glob.glob(os.path.join(hist, "FINAL*.nii*")))
        if finals:
            out["v1"] = finals[-1]
        for sub in ("review_correction", "review_redo"):
            finals = sorted(glob.glob(os.path.join(base, sub, "FINAL*.nii*")))
            if finals:
                out["v2"] = finals[-1]
                out["v2_kind"] = sub
                break
        return out

    def resampledSegs(self, code, study, imageName, source):
        """{'v0','v1','v2'} -> path of the resampled (+smoothed) mask made for this image."""
        base = os.path.join(self.resRoot, code, study, source)
        out = {}
        for v, n in RESAMPLED_INDEX.items():
            p = os.path.join(base, "SEG_%d_%s" % (n, imageName))
            if os.path.isfile(p):
                out[v] = p
        return out

    @staticmethod
    def _v0(histDir, code):
        """Last prompt-based segmentation before the first FINAL (same logic as src/user/utils.select_v0_seg)."""
        hfile = os.path.join(histDir, "history.json")
        try:
            with open(hfile) as f:
                records = json.load(f)
        except (OSError, ValueError):
            return None
        final = next((i for i, r in enumerate(records) if r.get("action", "").lower() == "final" or r.get("is_final")), -1)
        if final < 0:
            return None
        actions = ("prompt", "undo") if code == "OS_000109" else ("prompt",)
        for r in reversed(records[:final]):
            fn = r.get("filename")
            if fn and r.get("action", "").lower() in actions and os.path.isfile(os.path.join(histDir, fn)):
                return os.path.join(histDir, fn)
        return None

    # ---- grid matching (which images could the segmentation belong to) -----------------------
    _gridCache = {}

    @classmethod
    def gridInfo(cls, path):
        """(size, spacing, physical bbox centre) read from the header only; None if unreadable."""
        if path in cls._gridCache:
            return cls._gridCache[path]
        info = None
        try:
            import SimpleITK as sitk

            r = sitk.ImageFileReader()
            r.SetFileName(path)
            r.ReadImageInformation()
            size, sp, org, d = r.GetSize(), r.GetSpacing(), r.GetOrigin(), r.GetDirection()
            if len(size) == 3:
                ctr = [org[i] + sum(d[i * 3 + j] * sp[j] * (size[j] - 1) / 2.0 for j in range(3)) for i in range(3)]
                info = dict(size=tuple(size), spacing=tuple(sp), center=tuple(ctr))
        except Exception:
            logging.exception("could not read header of %s", path)
        cls._gridCache[path] = info
        return info

    @staticmethod
    def sameGrid(a, b, tol=1.0):
        if not a or not b:
            return False
        # axis order may be flipped/permuted between files: compare sorted size & spacing, and the physical centre
        return (sorted(a["size"]) == sorted(b["size"])
                and all(abs(x - y) < 0.02 for x, y in zip(sorted(a["spacing"]), sorted(b["spacing"])))
                and all(abs(x - y) < tol for x, y in zip(a["center"], b["center"])))

    # ---- info text ----------------------------------------------------------------------------------
    INFO_KEYS = [("Tumor_location", "Location"), ("location_tumor", "Site"), ("geslacht", "Sex"), ("Age_Start", "Age"),
                 ("Soft_Tissue_Exp", "Soft tissue exp."), ("Huvosnew", "Huvos"), ("volume_ml", "Volume (mL, v3)"),
                 ("modalities", "Modalities (pairs)")]

    def infoLines(self, code):
        row = self.info.get(code)
        if not row:
            return []
        lines = []
        for key, label in self.INFO_KEYS:
            v = (row.get(key) or "").strip()
            if v:
                if key == "Age_Start":
                    try:
                        v = "%.1f" % float(v.replace(",", "."))
                    except ValueError:
                        pass
                if key == "volume_ml":
                    v = "%.1f" % float(v)
                lines.append((label, v))
        return lines


class OSViewerWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        self.logic = OSViewerLogic()
        self.settings = qt.QSettings()
        self.images = []
        self.segPaths = {}  # version -> path for the current study
        self.sceneKey = None  # (subject, study) currently in the scene
        self.volumes = {}  # image path -> volume node
        self.segNodes = {}  # (source, version, image name or None) -> segmentation node
        self.shown = []  # images currently displayed
        self.viewOfImage = {}  # image name -> slice node id (side-by-side mode only)
        self.pathEdits = []

        # --- Paths ----------------------------------------------------------------
        paths = self._collapsible("Paths", collapsed=True)
        form = qt.QFormLayout(paths)
        self.imageEdit = self._pathRow(form, "Image root", "imageRoot", DEFAULT_IMAGE_ROOT, directory=True)
        self.segEdit = self._pathRow(form, "Segmentation root", "segRoot", DEFAULT_SEG_ROOT, directory=True)
        self.resEdit = self._pathRow(form, "Resampled seg root", "resRoot", DEFAULT_RESAMPLED_ROOT, directory=True)
        self.includedEdit = self._pathRow(form, "Included images CSV", "includedCsv", DEFAULT_INCLUDED_CSV)
        self.infoEdit = self._pathRow(form, "Info CSV (optional)", "infoCsv", os.path.normpath(DEFAULT_INFO_CSV))
        reload_ = qt.QPushButton("Reload")
        reload_.connect("clicked()", self.onReload)
        form.addRow(reload_)

        # --- Subject -------------------------------------------------------------------
        box = self._collapsible("Subject")
        lay = qt.QVBoxLayout(box)
        self.search = qt.QLineEdit()
        self.search.setPlaceholderText("Type an id, e.g. 12 or OS_000012 (Enter = load)")
        self.search.setClearButtonEnabled(True)
        self.search.connect("textChanged(QString)", self.populateSubjects)
        self.search.connect("returnPressed()", self.onLoad)
        lay.addWidget(self.search)
        self.subjectList = qt.QListWidget()
        self.subjectList.setMinimumHeight(110)
        self.subjectList.connect("currentItemChanged(QListWidgetItem*,QListWidgetItem*)", self.onSubjectChanged)
        self.subjectList.connect("itemDoubleClicked(QListWidgetItem*)", lambda _i: self.onLoad())
        lay.addWidget(self.subjectList)
        self.countLabel = qt.QLabel("")
        lay.addWidget(self.countLabel)
        self.infoLabel = qt.QLabel("")
        self.infoLabel.setWordWrap(True)
        lay.addWidget(self.infoLabel)

        # --- Images ------------------------------------------------------------------------
        box = self._collapsible("Images")
        lay = qt.QVBoxLayout(box)
        self.studyCombo = qt.QComboBox()
        self.studyCombo.connect("currentIndexChanged(int)", self.populateStudy)
        lay.addWidget(self.studyCombo)
        row = qt.QHBoxLayout()
        self.hideLoc = qt.QCheckBox("Hide localizers / DWI")
        self.hideLoc.checked = True
        self.hideLoc.connect("toggled(bool)", self.populateStudy)
        row.addWidget(self.hideLoc)
        self.onlyIncluded = qt.QCheckBox("Only included images")
        self.onlyIncluded.setToolTip("Images marked included=yes in included_images_app.csv")
        self.onlyIncluded.connect("toggled(bool)", self.populateStudy)
        row.addWidget(self.onlyIncluded)
        self.checkAll = qt.QCheckBox("Check / uncheck all")
        self.checkAll.connect("clicked(bool)", self.onCheckAll)
        row.addWidget(self.checkAll)
        lay.addLayout(row)
        self.imageList = qt.QListWidget()
        self.imageList.setMinimumHeight(150)
        self.imageList.connect("itemDoubleClicked(QListWidgetItem*)", self.onImageDoubleClicked)
        lay.addWidget(self.imageList)
        hint = qt.QLabel("Check = show side-by-side (up to 6, each in its own plane). Double-click = view that image alone "
                         "(four-up with 3D). [seg grid] = image on the native segmentation grid; [included: X] = in the "
                         "analysis set with modality X.")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        # --- Segmentations --------------------------------------------------------------------
        box = self._collapsible("Segmentation versions")
        lay = qt.QVBoxLayout(box)
        self.sourceCombo = qt.QComboBox()
        for key, label in SOURCES:
            self.sourceCombo.addItem(label, key)
        self.sourceCombo.setToolTip("Native: the masks as annotated (unsmoothed, one image grid per study).\n"
                                    "Resampled: one mask per image, registered/resampled onto that image's grid and smoothed "
                                    "(the masks used for radiomics). Files are numbered differently: v0=SEG_9, v1=SEG_0, v2=SEG_1.")
        self.sourceCombo.connect("currentIndexChanged(int)", self.onSourceChanged)
        lay.addWidget(self.sourceCombo)
        self.versionChecks = {}
        for v in VERSIONS:
            cb = qt.QCheckBox(VERSION_TEXT[v])
            c = VERSION_COLORS[v]
            cb.setStyleSheet("QCheckBox { color: rgb(%d,%d,%d); font-weight: bold; }" % tuple(int(x * 200) for x in c))
            cb.checked = True
            cb.connect("toggled(bool)", self.onVersionToggled)
            self.versionChecks[v] = cb
            lay.addWidget(cb)
        row = qt.QHBoxLayout()
        self.outline = qt.QCheckBox("Outline only (2D)")
        self.outline.checked = True
        self.outline.connect("toggled(bool)", self.onVersionToggled)
        row.addWidget(self.outline)
        self.show3d = qt.QCheckBox("Show surfaces in 3D")
        self.show3d.checked = True
        self.show3d.connect("toggled(bool)", self.onVersionToggled)
        row.addWidget(self.show3d)
        lay.addLayout(row)

        # --- Actions ----------------------------------------------------------------------------
        self.loadButton = qt.QPushButton("Load subject / study")
        self.loadButton.connect("clicked()", self.onLoad)
        self.layout.addWidget(self.loadButton)
        self.alignButton = qt.QPushButton("Align views to image")
        self.alignButton.setToolTip("Put every slice view in its image's own plane/tilt and centre on the lesion")
        self.alignButton.connect("clicked()", self.onAlignViews)
        self.layout.addWidget(self.alignButton)
        self.status = qt.QLabel("")
        self.status.setWordWrap(True)
        self.layout.addWidget(self.status)
        self.layout.addStretch(1)

        self.onReload()

    # ---- UI helpers ---------------------------------------------------------------------------------
    def _collapsible(self, title, collapsed=False):
        import ctk

        b = ctk.ctkCollapsibleButton()
        b.text = title
        b.collapsed = collapsed
        self.layout.addWidget(b)
        return b

    def _pathRow(self, form, label, key, default, directory=False):
        edit = qt.QLineEdit(self.settings.value(SETTINGS_PREFIX + key) or default)
        btn = qt.QPushButton("...")
        btn.setMaximumWidth(30)

        def browse():
            p = (qt.QFileDialog.getExistingDirectory(None, label, edit.text) if directory
                 else qt.QFileDialog.getOpenFileName(None, label, edit.text, "CSV (*.csv)"))
            if p:
                edit.setText(p)

        btn.connect("clicked()", browse)
        row = qt.QHBoxLayout()
        row.addWidget(edit)
        row.addWidget(btn)
        form.addRow(label, row)
        self.pathEdits.append((key, edit))
        return edit

    # ---- subjects / studies ----------------------------------------------------------------------------
    def onReload(self):
        for key, e in self.pathEdits:
            self.settings.setValue(SETTINGS_PREFIX + key, e.text)
        self.logic.configure(self.imageEdit.text, self.segEdit.text, self.infoEdit.text,
                             self.resEdit.text, self.includedEdit.text)
        self.onlyIncluded.setEnabled(bool(self.logic.included))
        self.populateSubjects()

    def populateSubjects(self, *_):
        q = self.search.text.strip().lower().replace(" ", "")
        num = q.replace("os_", "").lstrip("0")  # "12" / "000012" / "OS_000012" -> "12"
        self.subjectList.blockSignals(True)
        self.subjectList.clear()
        n = 0
        for code in self.logic.subjectCodes():
            if q and q not in code.lower() and not (num.isdigit() and code[3:].lstrip("0").startswith(num)):
                continue
            tags = []
            tags.append("img" if code in self.logic.imageSubjects else "no img")
            tags.append("seg" if code in self.logic.segSubjects else "no seg")
            item = qt.QListWidgetItem("%s   [%s]" % (code, ", ".join(tags)))
            item.setData(qt.Qt.UserRole, code)
            self.subjectList.addItem(item)
            n += 1
        self.subjectList.blockSignals(False)
        self.countLabel.setText("%d shown | %d images | %d with segmentation" % (
            n, len(self.logic.imageSubjects), len(self.logic.segSubjects)))
        if n:
            self.subjectList.setCurrentRow(0)
        else:
            self.onSubjectChanged(None, None)

    @property
    def currentCode(self):
        item = self.subjectList.currentItem()
        return item.data(qt.Qt.UserRole) if item else None

    def onSubjectChanged(self, current, _previous):
        code = current.data(qt.Qt.UserRole) if current else None
        self.studyCombo.blockSignals(True)
        self.studyCombo.clear()
        if code:
            for s in self.logic.studies(code):
                self.studyCombo.addItem(s)
        self.studyCombo.blockSignals(False)
        lines = self.logic.infoLines(code) if code else []
        self.infoLabel.setText("<br>".join("<b>%s</b>: %s" % l for l in lines))
        self.populateStudy()

    @property
    def source(self):
        return self.sourceCombo.currentData if hasattr(self, "sourceCombo") else "native"

    def populateStudy(self, *_):
        code, study = self.currentCode, self.studyCombo.currentText
        self.imageList.clear()
        self.images, self.segPaths = [], {}
        if not code or not study:
            return
        source = self.source
        self.segPaths = self.logic.segVersions(code, study)
        segGrid = None
        for v in ("v2", "v1", "v0"):
            if v in self.segPaths:
                segGrid = self.logic.gridInfo(self.segPaths[v])
                break
        for im in self.logic.images(code, study):
            im["onSegGrid"] = self.logic.sameGrid(im["grid"], segGrid)
            im["res"] = {} if source == "native" else self.logic.resampledSegs(code, study, im["name"], source)
            if self.hideLoc.checked and im["kind"] in ("Localizer", "DWI") and not im["onSegGrid"] and not im["included"]:
                continue
            if self.onlyIncluded.checked and self.onlyIncluded.enabled and not im["included"]:
                continue
            self.images.append(im)
        for im in self.images:
            tags = []
            if im["onSegGrid"] and source == "native":
                tags.append("seg grid")
            if im["included"]:
                tags.append("included: " + im["modality"])
            if source != "native":
                tags.append("seg: " + (" ".join(sorted(im["res"])) or "none"))
            text = "%s    %s%s%s" % (im["name"], im["kind"], " " + im["plane"] if im["plane"] else "",
                                     "    [" + "] [".join(tags) + "]" if tags else "")
            item = qt.QListWidgetItem(text)
            item.setFlags(item.flags() | qt.Qt.ItemIsUserCheckable)
            good = im["onSegGrid"] if source == "native" else (bool(im["res"]) and bool(im["included"] in (True, None)))
            item.setCheckState(qt.Qt.Checked if good else qt.Qt.Unchecked)
            self.imageList.addItem(item)
        if self.images and not any(self.imageList.item(i).checkState() == qt.Qt.Checked for i in range(len(self.images))):
            for i in range(min(3, len(self.images))):
                self.imageList.item(i).setCheckState(qt.Qt.Checked)
        for v in VERSIONS:
            have = v in self.segPaths if source == "native" else any(v in im["res"] for im in self.images)
            self.versionChecks[v].enabled = have
            self.versionChecks[v].setToolTip(self.segPaths.get(v, "") if source == "native" else
                                             ("SEG_%d_<image>.nii.gz" % RESAMPLED_INDEX[v] if have else "") or "not available")
        if source == "native":
            extra = " (%s)" % self.segPaths["v2_kind"] if "v2_kind" in self.segPaths else ""
            avail = ", ".join(v for v in VERSIONS if v in self.segPaths) or "none"
        else:
            extra = ""
            avail = ", ".join(v for v in VERSIONS if self.versionChecks[v].enabled) or "none"
        self.status.setText("%d images; %s segmentation versions: %s%s" % (len(self.images), source, avail, extra))

    def onSourceChanged(self, *_):
        checked = {im["name"] for i, im in enumerate(self.images) if self.imageList.item(i).checkState() == qt.Qt.Checked}
        wasLoaded = self.sceneKey == (self.currentCode, self.studyCombo.currentText)
        self.populateStudy()
        if wasLoaded and checked:
            for i, im in enumerate(self.images):
                self.imageList.item(i).setCheckState(qt.Qt.Checked if im["name"] in checked else qt.Qt.Unchecked)
            self.onLoad()

    def onCheckAll(self, checked):
        state = qt.Qt.Checked if checked else qt.Qt.Unchecked
        for i in range(self.imageList.count):
            self.imageList.item(i).setCheckState(state)

    # ---- loading into the scene --------------------------------------------------------------------------------
    def checkedImages(self):
        return [im for i, im in enumerate(self.images) if self.imageList.item(i).checkState() == qt.Qt.Checked][: len(SLICE_VIEW_NAMES)]

    def onLoad(self):
        code, study = self.currentCode, self.studyCombo.currentText
        if not code or not study:
            self.status.setText("Pick a subject first.")
            return
        chosen = self.checkedImages()
        if not chosen:
            self.status.setText("No image checked.")
            return
        self.show(chosen)

    def onImageDoubleClicked(self, item):
        self.show([self.images[self.imageList.row(item)]])

    def show(self, chosen):
        qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
        try:
            code, study = self.currentCode, self.studyCombo.currentText
            if self.sceneKey != (code, study):
                slicer.mrmlScene.Clear(0)
                self.volumes, self.segNodes = {}, {}
                self.sceneKey = (code, study)
            # forget nodes the user removed from the scene
            self.volumes = {p: n for p, n in self.volumes.items() if slicer.mrmlScene.IsNodePresent(n)}
            self.segNodes = {k: n for k, n in self.segNodes.items() if slicer.mrmlScene.IsNodePresent(n)}
            for im in chosen:
                if im["path"] not in self.volumes:
                    slicer.app.processEvents()
                    vol = slicer.util.loadVolume(im["path"])
                    vol.SetName(im["name"])
                    self.volumes[im["path"]] = vol
            source = self.source
            wanted = ([(v, None, p) for v, p in self.segPaths.items() if v in VERSIONS] if source == "native"
                      else [(v, im["name"], p) for im in chosen for v, p in im["res"].items()])
            for v, imgName, path in wanted:
                if (source, v, imgName) not in self.segNodes:
                    slicer.app.processEvents()
                    self.segNodes[(source, v, imgName)] = self.loadSeg(path, v, imgName)
            self.shown = chosen
            self.viewOfImage = {}
            if len(chosen) == 1:
                self.displaySingle(chosen[0])
            else:
                self.displayMulti(chosen)
            self.applySegDisplay()
            self.jumpToLesion()
            active = sorted({k[1] for k in self.activeSegKeys()})
            self.status.setText("%s / %s: %d image(s), %s segmentation %s" % (
                code, study, len(chosen), source, ", ".join(active) or "none"))
        except Exception as exc:
            logging.exception("OSViewer load failed")
            slicer.util.errorDisplay("Load failed:\n%s" % exc)
        finally:
            qt.QApplication.restoreOverrideCursor()

    @staticmethod
    def loadSeg(path, version, imageName=None):
        node = slicer.util.loadSegmentation(path)
        node.SetName("seg %s%s" % (version, " " + imageName if imageName else ""))
        segmentation = node.GetSegmentation()
        for i in range(segmentation.GetNumberOfSegments()):
            seg = segmentation.GetNthSegment(i)
            seg.SetColor(*VERSION_COLORS[version])
            seg.SetName("tumour %s" % version)
        return node

    # ---- segmentation display ----------------------------------------------------------------------------------------
    def onVersionToggled(self, *_):
        self.applySegDisplay()

    def activeSegKeys(self):
        """Keys of the loaded masks that belong to the chosen source and to a displayed image."""
        names = {im["name"] for im in self.shown}
        return [k for k in self.segNodes if k[0] == self.source and (k[2] is None or k[2] in names)]

    def applySegDisplay(self):
        active = set(self.activeSegKeys())
        multi = len(self.shown) > 1
        for key, node in self.segNodes.items():
            _src, v, imgName = key
            dn = node.GetDisplayNode()
            if not dn:
                node.CreateDefaultDisplayNodes()
                dn = node.GetDisplayNode()
            on = key in active and self.versionChecks[v].checked
            dn.SetVisibility(on)
            # per-image (resampled) masks only appear in the view of their own image
            dn.SetViewNodeIDs([self.viewOfImage[imgName]] if multi and imgName in self.viewOfImage else [])
            dn.SetVisibility2DFill(not self.outline.checked)
            dn.SetVisibility2DOutline(True)
            dn.SetOpacity2DFill(0.4)
            dn.SetSliceIntersectionThickness(2)
            dn.SetVisibility3D(on and self.show3d.checked)
            dn.SetOpacity3D(0.6)
            if on and self.show3d.checked and not node.GetSegmentation().ContainsRepresentation("Closed surface"):
                node.CreateClosedSurfaceRepresentation()

    def jumpToLesion(self):
        """Centre all slice views on the centroid of the tumour (most reviewed version first)."""
        import numpy as np
        import vtk

        for key in sorted(self.activeSegKeys(), key=lambda k: (-VERSIONS.index(k[1]), self.imageIndex(k[2]))):
            label = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode")
            try:
                slicer.modules.segmentations.logic().ExportAllSegmentsToLabelmapNode(self.segNodes[key], label)
                idx = np.argwhere(slicer.util.arrayFromVolume(label) > 0)  # (k, j, i)
                if not len(idx):
                    continue
                k, j, i = idx.mean(axis=0)
                m = vtk.vtkMatrix4x4()
                label.GetIJKToRASMatrix(m)
                c = m.MultiplyPoint([i, j, k, 1.0])
                slicer.modules.markups.logic().JumpSlicesToLocation(c[0], c[1], c[2], True)
                return
            finally:
                slicer.mrmlScene.RemoveNode(label)

    def imageIndex(self, name):
        names = [im["name"] for im in self.shown]
        return names.index(name) if name in names else 0

    # ---- layouts ---------------------------------------------------------------------------------------------------------------
    @staticmethod
    def nativeOrientation(vol):
        """'Axial' / 'Coronal' / 'Sagittal' = the plane the image was acquired in (its thick-slice axis)."""
        import numpy as np
        import vtk

        m = vtk.vtkMatrix4x4()
        vol.GetIJKToRASDirectionMatrix(m)
        through = int(np.argmax(vol.GetSpacing()))
        col = [abs(m.GetElement(r, through)) for r in range(3)]  # R, A, S components
        return ("Sagittal", "Coronal", "Axial")[int(np.argmax(col))]

    def alignSliceToVolume(self, sliceNode, vol, orientation=None):
        """Put a slice view exactly in the image's own grid (follows oblique acquisitions)."""
        sliceNode.SetOrientation(orientation or self.nativeOrientation(vol))
        sliceNode.RotateToVolumePlane(vol)

    def onAlignViews(self):
        """Re-align the slice views to the displayed image(s) and re-centre on the lesion."""
        if not self.shown or any(im["path"] not in self.volumes for im in self.shown):
            self.status.setText("Nothing loaded yet.")
            return
        lm = slicer.app.layoutManager()
        if len(self.shown) == 1:
            vol = self.volumes[self.shown[0]["path"]]
            for name, ori in (("Red", "Axial"), ("Green", "Coronal"), ("Yellow", "Sagittal")):
                self.alignSliceToVolume(lm.sliceWidget(name).mrmlSliceNode(), vol, ori)
        else:
            for i, im in enumerate(self.shown):
                widget = lm.sliceWidget(SLICE_VIEW_NAMES[i])
                if widget:
                    self.alignSliceToVolume(widget.mrmlSliceNode(), self.volumes[im["path"]])
                    widget.sliceLogic().FitSliceToAll()
        self.jumpToLesion()
        self.status.setText("Views aligned to the image grid.")

    def displaySingle(self, im):
        vol = self.volumes[im["path"]]
        slicer.util.setSliceViewerLayers(background=vol, foreground=None, label=None, fit=True)
        slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
        slicer.app.processEvents()
        for name, ori in (("Red", "Axial"), ("Green", "Coronal"), ("Yellow", "Sagittal")):
            self.alignSliceToVolume(slicer.app.layoutManager().sliceWidget(name).mrmlSliceNode(), vol, ori)
        view = slicer.app.layoutManager().threeDWidget(0).threeDView()
        view.resetFocalPoint()
        view.resetCamera()

    def ensureSliceViews(self, n):
        lm = slicer.app.layoutManager()
        for i in range(3, n):
            name = SLICE_VIEW_NAMES[i]
            if lm.sliceWidget(name) is None:
                node = slicer.mrmlScene.CreateNodeByClass("vtkMRMLSliceNode")
                node.SetName(name)
                node.SetLayoutName(name)
                node.SetLayoutLabel(str(i + 1))
                node.SetLayoutColor(*[int(SLICE_VIEW_COLORS[i][k:k + 2], 16) / 255.0 for k in (1, 3, 5)])
                node.SetOrientation("Axial")
                slicer.mrmlScene.AddNode(node)

    @staticmethod
    def sideBySideLayout(n):
        cols = n if n <= 3 else 3
        xml = '<layout type="vertical">'
        for r in [SLICE_VIEW_NAMES[i:i + cols] for i in range(0, n, cols)]:
            xml += '<item><layout type="horizontal">'
            for name in r:
                i = SLICE_VIEW_NAMES.index(name)
                xml += ('<item><view class="vtkMRMLSliceNode" singletontag="%s">'
                        '<property name="orientation" action="default">Axial</property>'
                        '<property name="viewlabel" action="default">%d</property>'
                        '<property name="viewcolor" action="default">%s</property>'
                        '</view></item>') % (name, i + 1, SLICE_VIEW_COLORS[i])
            xml += "</layout></item>"
        return xml + "</layout>"

    def displayMulti(self, chosen):
        n = len(chosen)
        self.ensureSliceViews(n)
        lm = slicer.app.layoutManager()
        layoutNode = lm.layoutLogic().GetLayoutNode()
        layoutId = slicer.vtkMRMLLayoutNode.SlicerLayoutUserView + n
        xml = self.sideBySideLayout(n)
        if layoutNode.GetLayoutDescription(layoutId):
            layoutNode.SetLayoutDescription(layoutId, xml)
        else:
            layoutNode.AddLayoutDescription(layoutId, xml)
        lm.setLayout(layoutId)
        slicer.app.processEvents()
        for i, im in enumerate(chosen):
            widget = lm.sliceWidget(SLICE_VIEW_NAMES[i])
            if widget is None:
                continue
            vol = self.volumes[im["path"]]
            composite = widget.mrmlSliceCompositeNode()
            composite.SetBackgroundVolumeID(vol.GetID())
            composite.SetForegroundVolumeID(None)
            composite.SetLabelVolumeID(None)
            self.alignSliceToVolume(widget.mrmlSliceNode(), vol)
            self.viewOfImage[im["name"]] = widget.mrmlSliceNode().GetID()
            widget.sliceLogic().FitSliceToAll()
