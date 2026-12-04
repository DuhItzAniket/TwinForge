TwinForge - fonts
====================

The app UI uses Atkinson Hyperlegible Next (body and headings) and
Atkinson Hyperlegible Mono (numbers, file names). Both are licensed under the
SIL Open Font License, Version 1.1 (full text in OFL.txt next to this file).

  Atkinson Hyperlegible Next
  Copyright 2020-2024 The Atkinson Hyperlegible Next Project Authors
  (https://github.com/googlefonts/atkinson-hyperlegible-next)

  Atkinson Hyperlegible Mono
  Copyright 2020-2024 The Atkinson Hyperlegible Mono Project Authors
  (https://github.com/googlefonts/atkinson-hyperlegible-next-mono)

Where the files come from
-------------------------
* AtkinsonHyperlegibleNext-Variable.ttf and AtkinsonHyperlegibleMono-Regular.ttf
  are unmodified copies of the fonts shipped with the mujoco-studio 4.0.1 Python
  package (.venv/Lib/site-packages/mujoco/studio/assets/).
* AtkinsonHyperlegibleNext-{Regular,Medium,SemiBold,Bold,ExtraBold}.ttf are
  static instances of that variable font at wght 400/500/600/700/800, made with
  fontTools.varLib.instancer (pygame cannot select a weight of a variable font).
  Only the weight axis was fixed and the style names updated; no outlines were
  edited. The font declares no Reserved Font Name, so these derived files keep
  the family name and remain under the OFL 1.1 (see OFL.txt).

Fallback: if these files are missing the app uses Segoe UI from Windows, then
pygame's default font.
