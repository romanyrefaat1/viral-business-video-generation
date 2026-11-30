# Retrieval benchmark

- Brand: go-native
- Candidate depth: 5
- Cases: 19 (18 with expected recipe labels)
- Hit@1: 1.0
- Hit@5: 1.0
- Mean reciprocal rank: 1.0
- Empty results: 0
- Hard-constraint violations: 0
- Unsatisfied hard constraints: 0

## Cases

| Case | Expected recipes | Retrieved recipes | Hit@1 | Hit@K |
|---|---|---|---:|---:|
| wardrobe-01 | FR01, FR03 | FR01, FR03, FR12, FR02, FR04 | True | True |
| wardrobe-02 | FR01, FR03 | FR01, FR03, FR12, FR04, FR02 | True | True |
| couple-01 | FR02, FR11, FR12 | FR02, FR12, FR11, FR01, FR03 | True | True |
| couple-02 | FR02, FR11, FR12 | FR12, FR02, FR11, FR01, FR03 | True | True |
| drop-01 | FR07, FR08, FR09 | FR07, FR08, FR09, FR01, FR10 | True | True |
| drop-02 | FR07, FR08, FR09 | FR08, FR07, FR09, FR06, FR01 | True | True |
| drop-03 | FR07, FR08, FR09 | FR07, FR08, FR09, FR06, FR10 | True | True |
| showcase-01 | FR06, FR10 | FR10, FR06, FR01, FR04, FR11 | True | True |
| showcase-02 | FR06, FR10 | FR10, FR06, FR05, FR07, FR01 | True | True |
| slogan-01 | FR05 | FR05, FR03, FR01, FR12, FR02 | True | True |
| delivery-01 | FR04 | FR04, FR12, FR01, FR11, FR02 | True | True |
| delivery-02 | FR04 | FR04, FR12, FR11, FR01, FR03 | True | True |
| single-01 | FR03, FR12 | FR12, FR03, FR05, FR03 | True | True |
| single-02 | FR03, FR12 | FR12, FR03, FR05, FR03 | True | True |
| ar-couple-01 | FR02, FR11, FR12 | FR12, FR02, FR11, FR03, FR01 | True | True |
| ar-drop-01 | FR07, FR08, FR09 | FR08, FR07, FR09, FR06, FR01 | True | True |
| ar-delivery-01 | FR04 | FR04, FR12, FR11, FR01, FR02 | True | True |
| ar-slogan-01 | FR05 | FR05, FR03, FR01, FR12, FR02 | True | True |
| broad-01 | — | FR12, FR08, FR03, FR02, FR05 | False | False |

## Interpretation

Expected recipe groups are routing targets for human review, not objective truth or a measure of virality. Inspect each case's candidate reasons in results.json before changing weights or route triggers.