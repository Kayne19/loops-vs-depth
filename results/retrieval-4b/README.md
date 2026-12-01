# Sparse retrieval across effective depth

Run with `.venv/bin/python -m lm.retrieval runs/main-grouped runs/main-flop-matched`.

This compares the completed 4B-token checkpoints on the first 16 nonoverlapping
4096-token validation windows, at 64 evenly spaced query positions per window.
Both networks execute 24 core applications. The recurrent model executes blocks
1–8 three times; the deeper model executes 24 distinct blocks. Dense prelude and
coda layers are outside the plotted depth axis.

The capture observes the actual top-64 chunk selection during the forward pass.
The sliding window and sink are excluded. Queries begin at position 387 (zero
based), where 65 chunks are eligible, to exclude forced full-history selection.
Chunks are pooled representations with overlapping eight-token support at a
four-token stride; overlap measures chunk identities, not attention mass or
equivalence of their representations. The same text and positions are used for
both networks. No test data or training updates are used.

| Measurement | Result |
| --- | ---: |
| Jaccard at matching effective depths | 0.2669 |
| Standard error across 16 window means | 0.0067 |
| Jaccard averaged over all depth pairings | 0.2488 |
| Matching depth advantage | 0.0181 |
| Independent uniform chunk selection reference | 0.1239 |
| Jaccard of the union across all depths | 0.7088 |
| Mean absolute first retrieval depth difference, shared chunks | 4.53 layers |
| Shared chunks first retrieved at the same depth | 15.7% |

There is some preference for matching effective depth, but the heatmap does not
show a strong diagonal. The networks share more retrieved history over their
whole execution than at an individual depth. This alone does not establish an
equivalent computation or a consistent reordering.

The uniform reference is conditioned on the eligible history size at each query;
it does not control for shared recency preferences. Union overlap grows with
the number of applications, so its absolute value should be interpreted with
that in mind. First retrieval statistics condition on chunks selected by both
networks. The best matching layer list is descriptive, with no monotonicity
constraint. These are initial measurements on one trained seed, not independent
replications across training seeds. Query positions and layers are correlated;
the uncertainty unit is a validation window.

`summary.json` includes execution layouts, checkpoint steps, input hash, query
positions, and the full overlap matrix. `selections.npz` stores the captured
chunk ids (window, depth, query, selected chunk), query positions, and each
window's overlap matrix. `depth_overlap.png` plots the mean matrix.
