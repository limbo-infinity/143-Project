# Source provenance

These are text snapshots retrieved from the supplied project files. The PDF
sources are extracted text, not complete binary copies; their page markers are
preserved. The handoff's two supplied filename variants had identical text.

| Local snapshot | Original source |
|---|---|
| `proposal_extracted.txt` | [CS 143 Project (1).pdf](https://chatgpt.com/library?file_id=libfile_fde3_f-21b379c6e7788191a7f3bc97314d69d3_57d58f0afb548191a250266462613351&account_id=personal) |
| `research_notes_extracted.txt` | [CS 143 Project.pdf](https://chatgpt.com/library?file_id=libfile_fde3_f-1ed84b006aa881918a62276c56ce64ce_57d58f0afb548191a250266462613351&account_id=personal) |
| `gpu_scheduling_parameters.md` | [gpu_scheduling_parameters.md](https://chatgpt.com/library?file_id=libfile_fde3_f-4bcd35abb9d08191b059c8a77ed84f60_57d58f0afb548191a250266462613351&account_id=personal) |
| `TOMMASO_HANDOFF.md` | [TOMMASO_HANDOFF(1).md](https://chatgpt.com/library?file_id=libfile_fde3_f-2e53eb8958608191ab6966efb90dd669_57d58f0afb548191a250266462613351&account_id=personal) |

YAML records the executable interpretation. The parameter-sheet baseline
distributions are preserved. Active fractions, memory budgets, speed profiles,
power, cooling multipliers, network payloads and inference/query costs are added
synthetic assumptions with inline comments. The original research-scheduler
source from Karen was not available; implementations here follow the handoff
contracts and explicitly identified extensions. No policy is represented as a
verified reproduction of its complete paper.

Every experiment copies its referenced snapshots and hashes their exact local
contents. This establishes the evidence used by that run; it is not a hash of
the original PDFs or a claim of measured hardware calibration.
