# SHERLOCK publication analysis
Run `python generate.py SHERLOCK-Publication-Data.zip` (numpy, scipy, matplotlib). The input archive is not duplicated here. Figures are exported as PNG 600 DPI, PDF and SVG. The architecture is schematic; dataset figure is distribution, not exclusion flow. Training plot covers the supplied continuation log only. Letter frequencies are empirical final reference frequencies, not population estimates. Timing compares different measurement definitions, not standalone latency. Bootstrap intervals use 10,000 independent paired resamples, seed 299; corpus/key clustering is not accounted for. Frequency McNemar p-value underflows floating point (report p<0.001, not zero).


Related work: Aldarrab & May (2021), https://aclanthology.org/2021.acl-long.561/ ; Kambhatla et al. (2018), https://aclanthology.org/D18-1102/ .
