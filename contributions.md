# Contribution and research integrity notes

This repository extends a supplied data archive into a reproducible forecasting baseline.

- **Original input:** Renewable Electricity Q3 Dataset v2 archive, including its existing audit and dictionary. The supplied files do not identify the creator(s) or provide their original processing scripts. Credit should be updated with the actual people and roles after confirmation.
- **AI-assisted extension:** ChatGPT assisted in designing the experiments, writing the Python implementation, producing visualizations, drafting the English documentation and implementing tests. The reported experiments and tests were actually executed on the supplied dataset. This is not a claim that the repository owner independently wrote every line.
- **Research ownership:** The repository owner should review code, verify provenance, repeat the experiment and add an accurate account of their own research contributions, decisions, supervision and collaborators before using the project in an application. Do not claim publication, independent authorship, institutional affiliation or novel findings that have not been established.

Questions the project owner should be able to explain:

1. Why is a chronological split necessary for a forecasting task?
2. What does the persistence baseline represent, and why compare against a stronger trend baseline?
3. Why can MAE and RMSLE recommend different models?
4. What exactly does the one-year data delay test establish, and what does it not establish?
5. What data was missing, and how was this handled?
6. What work did the owner personally carry out, and what did AI or collaborators contribute?

Code licensing is not yet selected by the repository owner. Third-party data retain their source-specific terms; see the data README. Only select an open-source code license after confirming rights over the code and any collaborators' contributions.
