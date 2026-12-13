"""Single source of truth for mission deployment batch sizes.

Mission 1 moved from 4 to 8 on 2026-09-06. The sealed probe
`outputs/m1_deployment_batch_probe_protocol.json` (SHA f62fb620…) ran batches
{4, 8, 16} on the released Validation 3,640 with an explicit diagnostic
override, and `outputs/m1_batch_probe_result.json` (SHA 256f6135…) recorded
4 -> 3,583, 8 -> 3,586, 16 -> 3,586. The pre-registered rule keeps batch 4 only
when it ties for the maximum; it did not, so the smaller of the tied winners
wins. The binding record is `outputs/m1_batch8_contract_amendment.json`.

That probe is `official_score: false`. The Mission 1 official score is whatever
a default-argument deployment run of the batch-8 ZIP produces; 3,586 is not an
official score until that run completes.
"""

M1_DEPLOYMENT_BATCH_SIZE = 8
M2_DEPLOYMENT_BATCH_SIZE = 16
M3_DEPLOYMENT_BATCH_SIZE = 16

#: The value each mission's ZIP manifest must declare and each deployment run must use.
DEPLOYMENT_BATCH_SIZE = {
    1: M1_DEPLOYMENT_BATCH_SIZE,
    2: M2_DEPLOYMENT_BATCH_SIZE,
    3: M3_DEPLOYMENT_BATCH_SIZE,
}

#: Superseded contract values kept so historical artifacts stay interpretable.
SUPERSEDED_DEPLOYMENT_BATCH_SIZE = {
    1: (
        {
            "batch_size": 4,
            "until": "2026-09-06",
            "superseded_by": "outputs/m1_batch8_contract_amendment.json",
            "note": (
                "Artifacts produced before this date, including every batch-4 M1 cache and "
                "the probe arms themselves, are development history and are not official "
                "scores under the batch-8 contract."
            ),
        },
    ),
}
