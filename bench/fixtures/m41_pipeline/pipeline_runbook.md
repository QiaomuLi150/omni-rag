# Request pipeline runbook

*Fixture document written for the M4.1 acceptance test (project-owned, domain-neutral).*

## Cache configuration

The request pipeline's cache uses least-recently-used eviction with a capacity of 512 entries. An entry expires 90 seconds after it was stored. The cache is cleared whenever the pipeline is redeployed.
