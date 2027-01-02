# P3-1

Registration `631e447db9cce29bb04fa52314fa287b009617a438eebdef0bd0676b3e0ee77a` at 2027-01-01T16:42:24.573851+00:00

Previous bank `d3af5e67cf1c7ee58da4dc21dbb7e5d73a26bd09cff2996c2c5842e03c5be0ad`

Learning slot  no_eligible_learner

Paired differences use left minus right. Seeds are averaged within scene, then scenes within ADS. Intervals are 95% paired ADS bootstrap percentiles. P values are two-sided exact sign flips. Undefined recall excludes the whole affected ADS for that endpoint.

|Candidate|highD_LVD|highD_CutIn|exiD_Merging|inD_SCP|inD_LTAP|rounD_Roundabout|
|---|---|---|---|---|---|---|
|route_beam|hits|hits|hits|skipped_not_admitted|hits|skipped_not_admitted|
|route_nonlinear_mpc|hits|hits|hits|hits|skipped_not_admitted|skipped_not_admitted|
|route_uct|hits|hits|hits|hits|hits|skipped_not_admitted|
|bcql|skipped_not_admitted|hits|hits|hits|empty_road, hits|empty_road, hits, noncollision_offroad|
|md_cdt|empty_road, hits, noncollision_offroad|empty_road, noncollision_offroad|empty_road, hits, noncollision_offroad|hits|hits|empty_road, hits, noncollision_offroad|
|md_cpq_hist|reserve|reserve|hits|empty_road, hits, noncollision_offroad|empty_road, hits, noncollision_offroad|hits|
|bearl|empty_road, noncollision_offroad|empty_road, noncollision_offroad|empty_road, noncollision_offroad|hits|hits, noncollision_offroad|empty_road, hits, noncollision_offroad|
|ts2c_bc_teacher|hits|hits|hits, noncollision_offroad|hits|hits|hits|
|md_td3_fresh|hits, noncollision_offroad|noncollision_offroad|reserve|hits|hits|reserve|

Single source per scene

- highD_LVD  target_linear_mpc
- highD_CutIn  route_idm_mobil
- exiD_Merging  route_fvdm_lane
- inD_SCP  md_ppo_expert
- inD_LTAP  copo_inter
- rounD_Roundabout  ippo_inter

## full_m6 / existing

|Contrast|Metric|ADS|Delta|95% CI|p|p min|
|---|---|---:|---:|---|---:|---:|
|Ours - U1_v2|AURC|5|-0.0036815|[-0.00858616, 0.00017923]|0.3125|0.0625|
|Ours - U1_v2|R(100)|5|-0.0116673|[-0.025649, 0.000558387]|0.4375|0.0625|
|Ours - U1_v2|NLL@20|8|-0.00233429|[-0.00329397, -0.00106268]|0.015625|0.0078125|
|Ours - U1_v2|Brier@20|8|-0.000517436|[-0.000934795, -3.72367e-05]|0.0859375|0.0078125|
|Ours - embed_only|AURC|5|0.011439|[0.00436751, 0.0190362]|0.0625|0.0625|
|Ours - embed_only|R(100)|5|0.0198543|[-0.00355182, 0.0460147]|0.3125|0.0625|
|Ours - embed_only|NLL@20|8|-0.0605916|[-0.0735818, -0.0520093]|0.0078125|0.0078125|
|Ours - embed_only|Brier@20|8|-0.0181254|[-0.0229711, -0.0141574]|0.0078125|0.0078125|
|Ours - CM-SPGP|AURC|5|0.0247383|[0.00984877, 0.0417367]|0.0625|0.0625|
|Ours - CM-SPGP|R(100)|5|0.0468241|[0.0142418, 0.0811225]|0.0625|0.0625|
|Ours - CM-SPGP|NLL@20|8|-0.0446805|[-0.0544502, -0.0378947]|0.0078125|0.0078125|
|Ours - CM-SPGP|Brier@20|8|-0.0134114|[-0.0170077, -0.010169]|0.0078125|0.0078125|
|Ours - Pooling-Only|AURC|5|0.0439671|[0.00966821, 0.0787896]|0.0625|0.0625|
|Ours - Pooling-Only|R(100)|5|0.060246|[0.0172103, 0.103737]|0.0625|0.0625|
|Ours - Pooling-Only|NLL@20|8|-0.0150738|[-0.0233684, -0.00656238]|0.0234375|0.0078125|
|Ours - Pooling-Only|Brier@20|8|-0.00642223|[-0.00974645, -0.00314566]|0.0234375|0.0078125|
|Ours - Binary-Strict-GP|AURC|5|0.0855778|[0.053279, 0.122572]|0.0625|0.0625|
|Ours - Binary-Strict-GP|R(100)|5|0.117834|[0.0727064, 0.164933]|0.0625|0.0625|
|Ours - Binary-Strict-GP|NLL@20|8|-0.178279|[-0.214953, -0.144613]|0.0078125|0.0078125|
|Ours - Binary-Strict-GP|Brier@20|8|-0.0632217|[-0.0793233, -0.047166]|0.0078125|0.0078125|
|Ours - HyperBO|AURC|5|0.0283458|[0.00100045, 0.062791]|0.25|0.0625|
|Ours - HyperBO|R(100)|5|0.0407355|[0.0168075, 0.0771586]|0.0625|0.0625|
|Ours - HyperBO|NLL@20|8|-0.177477|[-0.278843, -0.0951509]|0.0078125|0.0078125|
|Ours - HyperBO|Brier@20|8|-0.0401798|[-0.0483518, -0.0319207]|0.0078125|0.0078125|
|Ours - ATSLG|AURC|5|0.0797607|[0.0533108, 0.107543]|0.0625|0.0625|
|Ours - ATSLG|R(100)|5|0.104502|[0.0638301, 0.148913]|0.0625|0.0625|
|Ours - ATSLG|NLL@20|8|-0.128149|[-0.150284, -0.108744]|0.0078125|0.0078125|
|Ours - ATSLG|Brier@20|8|-0.0475624|[-0.0576067, -0.0387262]|0.0078125|0.0078125|
|U1_v2 - Ours|AURC|5|0.0036815|[-0.00017923, 0.00858616]|0.3125|0.0625|
|U1_v2 - Ours|R(100)|5|0.0116673|[-0.000558387, 0.025649]|0.4375|0.0625|
|U1_v2 - Ours|NLL@20|8|0.00233429|[0.00106268, 0.00329397]|0.015625|0.0078125|
|U1_v2 - Ours|Brier@20|8|0.000517436|[3.72367e-05, 0.000934795]|0.0859375|0.0078125|

## full_m6 / new

|Contrast|Metric|ADS|Delta|95% CI|p|p min|
|---|---|---:|---:|---|---:|---:|
|Ours - U1_v2|AURC|0|NA|NA|NA|NA|
|Ours - U1_v2|R(100)|0|NA|NA|NA|NA|
|Ours - U1_v2|NLL@20|0|NA|NA|NA|NA|
|Ours - U1_v2|Brier@20|0|NA|NA|NA|NA|
|Ours - embed_only|AURC|0|NA|NA|NA|NA|
|Ours - embed_only|R(100)|0|NA|NA|NA|NA|
|Ours - embed_only|NLL@20|0|NA|NA|NA|NA|
|Ours - embed_only|Brier@20|0|NA|NA|NA|NA|
|Ours - CM-SPGP|AURC|0|NA|NA|NA|NA|
|Ours - CM-SPGP|R(100)|0|NA|NA|NA|NA|
|Ours - CM-SPGP|NLL@20|0|NA|NA|NA|NA|
|Ours - CM-SPGP|Brier@20|0|NA|NA|NA|NA|
|Ours - Pooling-Only|AURC|0|NA|NA|NA|NA|
|Ours - Pooling-Only|R(100)|0|NA|NA|NA|NA|
|Ours - Pooling-Only|NLL@20|0|NA|NA|NA|NA|
|Ours - Pooling-Only|Brier@20|0|NA|NA|NA|NA|
|Ours - Binary-Strict-GP|AURC|0|NA|NA|NA|NA|
|Ours - Binary-Strict-GP|R(100)|0|NA|NA|NA|NA|
|Ours - Binary-Strict-GP|NLL@20|0|NA|NA|NA|NA|
|Ours - Binary-Strict-GP|Brier@20|0|NA|NA|NA|NA|
|Ours - HyperBO|AURC|0|NA|NA|NA|NA|
|Ours - HyperBO|R(100)|0|NA|NA|NA|NA|
|Ours - HyperBO|NLL@20|0|NA|NA|NA|NA|
|Ours - HyperBO|Brier@20|0|NA|NA|NA|NA|
|Ours - ATSLG|AURC|0|NA|NA|NA|NA|
|Ours - ATSLG|R(100)|0|NA|NA|NA|NA|
|Ours - ATSLG|NLL@20|0|NA|NA|NA|NA|
|Ours - ATSLG|Brier@20|0|NA|NA|NA|NA|
|U1_v2 - Ours|AURC|0|NA|NA|NA|NA|
|U1_v2 - Ours|R(100)|0|NA|NA|NA|NA|
|U1_v2 - Ours|NLL@20|0|NA|NA|NA|NA|
|U1_v2 - Ours|Brier@20|0|NA|NA|NA|NA|

## full_m6 / all

|Contrast|Metric|ADS|Delta|95% CI|p|p min|
|---|---|---:|---:|---|---:|---:|
|Ours - U1_v2|AURC|5|-0.0036815|[-0.00858616, 0.00017923]|0.3125|0.0625|
|Ours - U1_v2|R(100)|5|-0.0116673|[-0.025649, 0.000558387]|0.4375|0.0625|
|Ours - U1_v2|NLL@20|8|-0.00233429|[-0.00329397, -0.00106268]|0.015625|0.0078125|
|Ours - U1_v2|Brier@20|8|-0.000517436|[-0.000934795, -3.72367e-05]|0.0859375|0.0078125|
|Ours - embed_only|AURC|5|0.011439|[0.00436751, 0.0190362]|0.0625|0.0625|
|Ours - embed_only|R(100)|5|0.0198543|[-0.00355182, 0.0460147]|0.3125|0.0625|
|Ours - embed_only|NLL@20|8|-0.0605916|[-0.0735818, -0.0520093]|0.0078125|0.0078125|
|Ours - embed_only|Brier@20|8|-0.0181254|[-0.0229711, -0.0141574]|0.0078125|0.0078125|
|Ours - CM-SPGP|AURC|5|0.0247383|[0.00984877, 0.0417367]|0.0625|0.0625|
|Ours - CM-SPGP|R(100)|5|0.0468241|[0.0142418, 0.0811225]|0.0625|0.0625|
|Ours - CM-SPGP|NLL@20|8|-0.0446805|[-0.0544502, -0.0378947]|0.0078125|0.0078125|
|Ours - CM-SPGP|Brier@20|8|-0.0134114|[-0.0170077, -0.010169]|0.0078125|0.0078125|
|Ours - Pooling-Only|AURC|5|0.0439671|[0.00966821, 0.0787896]|0.0625|0.0625|
|Ours - Pooling-Only|R(100)|5|0.060246|[0.0172103, 0.103737]|0.0625|0.0625|
|Ours - Pooling-Only|NLL@20|8|-0.0150738|[-0.0233684, -0.00656238]|0.0234375|0.0078125|
|Ours - Pooling-Only|Brier@20|8|-0.00642223|[-0.00974645, -0.00314566]|0.0234375|0.0078125|
|Ours - Binary-Strict-GP|AURC|5|0.0855778|[0.053279, 0.122572]|0.0625|0.0625|
|Ours - Binary-Strict-GP|R(100)|5|0.117834|[0.0727064, 0.164933]|0.0625|0.0625|
|Ours - Binary-Strict-GP|NLL@20|8|-0.178279|[-0.214953, -0.144613]|0.0078125|0.0078125|
|Ours - Binary-Strict-GP|Brier@20|8|-0.0632217|[-0.0793233, -0.047166]|0.0078125|0.0078125|
|Ours - HyperBO|AURC|5|0.0283458|[0.00100045, 0.062791]|0.25|0.0625|
|Ours - HyperBO|R(100)|5|0.0407355|[0.0168075, 0.0771586]|0.0625|0.0625|
|Ours - HyperBO|NLL@20|8|-0.177477|[-0.278843, -0.0951509]|0.0078125|0.0078125|
|Ours - HyperBO|Brier@20|8|-0.0401798|[-0.0483518, -0.0319207]|0.0078125|0.0078125|
|Ours - ATSLG|AURC|5|0.0797607|[0.0533108, 0.107543]|0.0625|0.0625|
|Ours - ATSLG|R(100)|5|0.104502|[0.0638301, 0.148913]|0.0625|0.0625|
|Ours - ATSLG|NLL@20|8|-0.128149|[-0.150284, -0.108744]|0.0078125|0.0078125|
|Ours - ATSLG|Brier@20|8|-0.0475624|[-0.0576067, -0.0387262]|0.0078125|0.0078125|
|U1_v2 - Ours|AURC|5|0.0036815|[-0.00017923, 0.00858616]|0.3125|0.0625|
|U1_v2 - Ours|R(100)|5|0.0116673|[-0.000558387, 0.025649]|0.4375|0.0625|
|U1_v2 - Ours|NLL@20|8|0.00233429|[0.00106268, 0.00329397]|0.015625|0.0078125|
|U1_v2 - Ours|Brier@20|8|0.000517436|[3.72367e-05, 0.000934795]|0.0859375|0.0078125|

## full_m6 / external_validity

|Contrast|Metric|ADS|Delta|95% CI|p|p min|
|---|---|---:|---:|---|---:|---:|
|Ours - U1_v2|AURC|0|NA|NA|NA|NA|
|Ours - U1_v2|R(100)|0|NA|NA|NA|NA|
|Ours - U1_v2|NLL@20|0|NA|NA|NA|NA|
|Ours - U1_v2|Brier@20|0|NA|NA|NA|NA|
|Ours - embed_only|AURC|0|NA|NA|NA|NA|
|Ours - embed_only|R(100)|0|NA|NA|NA|NA|
|Ours - embed_only|NLL@20|0|NA|NA|NA|NA|
|Ours - embed_only|Brier@20|0|NA|NA|NA|NA|
|Ours - CM-SPGP|AURC|0|NA|NA|NA|NA|
|Ours - CM-SPGP|R(100)|0|NA|NA|NA|NA|
|Ours - CM-SPGP|NLL@20|0|NA|NA|NA|NA|
|Ours - CM-SPGP|Brier@20|0|NA|NA|NA|NA|
|Ours - Pooling-Only|AURC|0|NA|NA|NA|NA|
|Ours - Pooling-Only|R(100)|0|NA|NA|NA|NA|
|Ours - Pooling-Only|NLL@20|0|NA|NA|NA|NA|
|Ours - Pooling-Only|Brier@20|0|NA|NA|NA|NA|
|Ours - Binary-Strict-GP|AURC|0|NA|NA|NA|NA|
|Ours - Binary-Strict-GP|R(100)|0|NA|NA|NA|NA|
|Ours - Binary-Strict-GP|NLL@20|0|NA|NA|NA|NA|
|Ours - Binary-Strict-GP|Brier@20|0|NA|NA|NA|NA|
|Ours - HyperBO|AURC|0|NA|NA|NA|NA|
|Ours - HyperBO|R(100)|0|NA|NA|NA|NA|
|Ours - HyperBO|NLL@20|0|NA|NA|NA|NA|
|Ours - HyperBO|Brier@20|0|NA|NA|NA|NA|
|Ours - ATSLG|AURC|0|NA|NA|NA|NA|
|Ours - ATSLG|R(100)|0|NA|NA|NA|NA|
|Ours - ATSLG|NLL@20|0|NA|NA|NA|NA|
|Ours - ATSLG|Brier@20|0|NA|NA|NA|NA|
|U1_v2 - Ours|AURC|0|NA|NA|NA|NA|
|U1_v2 - Ours|R(100)|0|NA|NA|NA|NA|
|U1_v2 - Ours|NLL@20|0|NA|NA|NA|NA|
|U1_v2 - Ours|Brier@20|0|NA|NA|NA|NA|

## single_source_mismatch / existing

|Contrast|Metric|ADS|Delta|95% CI|p|p min|
|---|---|---:|---:|---|---:|---:|
|Ours - U1_v2|AURC|5|-0.00952113|[-0.0204435, -0.0026964]|0.0625|0.0625|
|Ours - U1_v2|R(100)|5|-0.0149017|[-0.0353015, -0.00197288]|0.0625|0.0625|
|Ours - U1_v2|NLL@20|8|-0.000542172|[-0.00296137, 0.00186069]|0.664062|0.0078125|
|Ours - U1_v2|Brier@20|8|-5.42694e-05|[-0.00105453, 0.000955297]|0.929688|0.0078125|
|Ours - embed_only|AURC|5|-0.016787|[-0.0309697, -0.00260434]|0.0625|0.0625|
|Ours - embed_only|R(100)|5|-0.0304503|[-0.0705671, 0.000960757]|0.375|0.0625|
|Ours - embed_only|NLL@20|8|-0.0108117|[-0.0177, -0.00427294]|0.03125|0.0078125|
|Ours - embed_only|Brier@20|8|-0.00156554|[-0.00384395, 0.000438764]|0.242188|0.0078125|
|Ours - CM-SPGP|AURC|5|0.0397472|[0.019307, 0.0648905]|0.0625|0.0625|
|Ours - CM-SPGP|R(100)|5|0.0307449|[0.0144933, 0.0447796]|0.0625|0.0625|
|Ours - CM-SPGP|NLL@20|8|-0.00242343|[-0.00672259, 0.00164804]|0.296875|0.0078125|
|Ours - CM-SPGP|Brier@20|8|0.000511806|[-0.000969844, 0.00205938]|0.546875|0.0078125|
|Ours - Pooling-Only|AURC|5|0.0410048|[0.0188573, 0.0660486]|0.0625|0.0625|
|Ours - Pooling-Only|R(100)|5|0.0325503|[0.0151862, 0.0496517]|0.0625|0.0625|
|Ours - Pooling-Only|NLL@20|8|-0.0426486|[-0.0516728, -0.0346988]|0.0078125|0.0078125|
|Ours - Pooling-Only|Brier@20|8|-0.0136903|[-0.0161559, -0.011287]|0.0078125|0.0078125|
|Ours - Binary-Strict-GP|AURC|5|0.0183943|[-0.00944274, 0.0383934]|0.3125|0.0625|
|Ours - Binary-Strict-GP|R(100)|5|0.0136912|[-0.0204456, 0.0426625]|0.5|0.0625|
|Ours - Binary-Strict-GP|NLL@20|8|-0.0858971|[-0.108764, -0.0602559]|0.0078125|0.0078125|
|Ours - Binary-Strict-GP|Brier@20|8|-0.0264469|[-0.0364665, -0.0174343]|0.0078125|0.0078125|
|Ours - HyperBO|AURC|5|-0.0143199|[-0.0405886, 0.0106519]|0.4375|0.0625|
|Ours - HyperBO|R(100)|5|-0.0296617|[-0.0710828, 0.0139963]|0.375|0.0625|
|Ours - HyperBO|NLL@20|8|-0.614673|[-1.05092, -0.248613]|0.0078125|0.0078125|
|Ours - HyperBO|Brier@20|8|-0.0168599|[-0.0247581, -0.0101271]|0.0078125|0.0078125|
|Ours - ATSLG|AURC|5|0.0256969|[0.00254331, 0.0483116]|0.125|0.0625|
|Ours - ATSLG|R(100)|5|0.0100365|[-0.0305432, 0.0497619]|0.6875|0.0625|
|Ours - ATSLG|NLL@20|8|-0.0729231|[-0.0991958, -0.0479709]|0.0078125|0.0078125|
|Ours - ATSLG|Brier@20|8|-0.0253548|[-0.036086, -0.0155673]|0.0078125|0.0078125|
|U1_v2 - Ours|AURC|5|0.00952113|[0.0026964, 0.0204435]|0.0625|0.0625|
|U1_v2 - Ours|R(100)|5|0.0149017|[0.00197288, 0.0353015]|0.0625|0.0625|
|U1_v2 - Ours|NLL@20|8|0.000542172|[-0.00186069, 0.00296137]|0.664062|0.0078125|
|U1_v2 - Ours|Brier@20|8|5.42694e-05|[-0.000955297, 0.00105453]|0.929688|0.0078125|

## single_source_mismatch / new

|Contrast|Metric|ADS|Delta|95% CI|p|p min|
|---|---|---:|---:|---|---:|---:|
|Ours - U1_v2|AURC|0|NA|NA|NA|NA|
|Ours - U1_v2|R(100)|0|NA|NA|NA|NA|
|Ours - U1_v2|NLL@20|0|NA|NA|NA|NA|
|Ours - U1_v2|Brier@20|0|NA|NA|NA|NA|
|Ours - embed_only|AURC|0|NA|NA|NA|NA|
|Ours - embed_only|R(100)|0|NA|NA|NA|NA|
|Ours - embed_only|NLL@20|0|NA|NA|NA|NA|
|Ours - embed_only|Brier@20|0|NA|NA|NA|NA|
|Ours - CM-SPGP|AURC|0|NA|NA|NA|NA|
|Ours - CM-SPGP|R(100)|0|NA|NA|NA|NA|
|Ours - CM-SPGP|NLL@20|0|NA|NA|NA|NA|
|Ours - CM-SPGP|Brier@20|0|NA|NA|NA|NA|
|Ours - Pooling-Only|AURC|0|NA|NA|NA|NA|
|Ours - Pooling-Only|R(100)|0|NA|NA|NA|NA|
|Ours - Pooling-Only|NLL@20|0|NA|NA|NA|NA|
|Ours - Pooling-Only|Brier@20|0|NA|NA|NA|NA|
|Ours - Binary-Strict-GP|AURC|0|NA|NA|NA|NA|
|Ours - Binary-Strict-GP|R(100)|0|NA|NA|NA|NA|
|Ours - Binary-Strict-GP|NLL@20|0|NA|NA|NA|NA|
|Ours - Binary-Strict-GP|Brier@20|0|NA|NA|NA|NA|
|Ours - HyperBO|AURC|0|NA|NA|NA|NA|
|Ours - HyperBO|R(100)|0|NA|NA|NA|NA|
|Ours - HyperBO|NLL@20|0|NA|NA|NA|NA|
|Ours - HyperBO|Brier@20|0|NA|NA|NA|NA|
|Ours - ATSLG|AURC|0|NA|NA|NA|NA|
|Ours - ATSLG|R(100)|0|NA|NA|NA|NA|
|Ours - ATSLG|NLL@20|0|NA|NA|NA|NA|
|Ours - ATSLG|Brier@20|0|NA|NA|NA|NA|
|U1_v2 - Ours|AURC|0|NA|NA|NA|NA|
|U1_v2 - Ours|R(100)|0|NA|NA|NA|NA|
|U1_v2 - Ours|NLL@20|0|NA|NA|NA|NA|
|U1_v2 - Ours|Brier@20|0|NA|NA|NA|NA|

## single_source_mismatch / all

|Contrast|Metric|ADS|Delta|95% CI|p|p min|
|---|---|---:|---:|---|---:|---:|
|Ours - U1_v2|AURC|5|-0.00952113|[-0.0204435, -0.0026964]|0.0625|0.0625|
|Ours - U1_v2|R(100)|5|-0.0149017|[-0.0353015, -0.00197288]|0.0625|0.0625|
|Ours - U1_v2|NLL@20|8|-0.000542172|[-0.00296137, 0.00186069]|0.664062|0.0078125|
|Ours - U1_v2|Brier@20|8|-5.42694e-05|[-0.00105453, 0.000955297]|0.929688|0.0078125|
|Ours - embed_only|AURC|5|-0.016787|[-0.0309697, -0.00260434]|0.0625|0.0625|
|Ours - embed_only|R(100)|5|-0.0304503|[-0.0705671, 0.000960757]|0.375|0.0625|
|Ours - embed_only|NLL@20|8|-0.0108117|[-0.0177, -0.00427294]|0.03125|0.0078125|
|Ours - embed_only|Brier@20|8|-0.00156554|[-0.00384395, 0.000438764]|0.242188|0.0078125|
|Ours - CM-SPGP|AURC|5|0.0397472|[0.019307, 0.0648905]|0.0625|0.0625|
|Ours - CM-SPGP|R(100)|5|0.0307449|[0.0144933, 0.0447796]|0.0625|0.0625|
|Ours - CM-SPGP|NLL@20|8|-0.00242343|[-0.00672259, 0.00164804]|0.296875|0.0078125|
|Ours - CM-SPGP|Brier@20|8|0.000511806|[-0.000969844, 0.00205938]|0.546875|0.0078125|
|Ours - Pooling-Only|AURC|5|0.0410048|[0.0188573, 0.0660486]|0.0625|0.0625|
|Ours - Pooling-Only|R(100)|5|0.0325503|[0.0151862, 0.0496517]|0.0625|0.0625|
|Ours - Pooling-Only|NLL@20|8|-0.0426486|[-0.0516728, -0.0346988]|0.0078125|0.0078125|
|Ours - Pooling-Only|Brier@20|8|-0.0136903|[-0.0161559, -0.011287]|0.0078125|0.0078125|
|Ours - Binary-Strict-GP|AURC|5|0.0183943|[-0.00944274, 0.0383934]|0.3125|0.0625|
|Ours - Binary-Strict-GP|R(100)|5|0.0136912|[-0.0204456, 0.0426625]|0.5|0.0625|
|Ours - Binary-Strict-GP|NLL@20|8|-0.0858971|[-0.108764, -0.0602559]|0.0078125|0.0078125|
|Ours - Binary-Strict-GP|Brier@20|8|-0.0264469|[-0.0364665, -0.0174343]|0.0078125|0.0078125|
|Ours - HyperBO|AURC|5|-0.0143199|[-0.0405886, 0.0106519]|0.4375|0.0625|
|Ours - HyperBO|R(100)|5|-0.0296617|[-0.0710828, 0.0139963]|0.375|0.0625|
|Ours - HyperBO|NLL@20|8|-0.614673|[-1.05092, -0.248613]|0.0078125|0.0078125|
|Ours - HyperBO|Brier@20|8|-0.0168599|[-0.0247581, -0.0101271]|0.0078125|0.0078125|
|Ours - ATSLG|AURC|5|0.0256969|[0.00254331, 0.0483116]|0.125|0.0625|
|Ours - ATSLG|R(100)|5|0.0100365|[-0.0305432, 0.0497619]|0.6875|0.0625|
|Ours - ATSLG|NLL@20|8|-0.0729231|[-0.0991958, -0.0479709]|0.0078125|0.0078125|
|Ours - ATSLG|Brier@20|8|-0.0253548|[-0.036086, -0.0155673]|0.0078125|0.0078125|
|U1_v2 - Ours|AURC|5|0.00952113|[0.0026964, 0.0204435]|0.0625|0.0625|
|U1_v2 - Ours|R(100)|5|0.0149017|[0.00197288, 0.0353015]|0.0625|0.0625|
|U1_v2 - Ours|NLL@20|8|0.000542172|[-0.00186069, 0.00296137]|0.664062|0.0078125|
|U1_v2 - Ours|Brier@20|8|5.42694e-05|[-0.000955297, 0.00105453]|0.929688|0.0078125|

## single_source_mismatch / external_validity

|Contrast|Metric|ADS|Delta|95% CI|p|p min|
|---|---|---:|---:|---|---:|---:|
|Ours - U1_v2|AURC|0|NA|NA|NA|NA|
|Ours - U1_v2|R(100)|0|NA|NA|NA|NA|
|Ours - U1_v2|NLL@20|0|NA|NA|NA|NA|
|Ours - U1_v2|Brier@20|0|NA|NA|NA|NA|
|Ours - embed_only|AURC|0|NA|NA|NA|NA|
|Ours - embed_only|R(100)|0|NA|NA|NA|NA|
|Ours - embed_only|NLL@20|0|NA|NA|NA|NA|
|Ours - embed_only|Brier@20|0|NA|NA|NA|NA|
|Ours - CM-SPGP|AURC|0|NA|NA|NA|NA|
|Ours - CM-SPGP|R(100)|0|NA|NA|NA|NA|
|Ours - CM-SPGP|NLL@20|0|NA|NA|NA|NA|
|Ours - CM-SPGP|Brier@20|0|NA|NA|NA|NA|
|Ours - Pooling-Only|AURC|0|NA|NA|NA|NA|
|Ours - Pooling-Only|R(100)|0|NA|NA|NA|NA|
|Ours - Pooling-Only|NLL@20|0|NA|NA|NA|NA|
|Ours - Pooling-Only|Brier@20|0|NA|NA|NA|NA|
|Ours - Binary-Strict-GP|AURC|0|NA|NA|NA|NA|
|Ours - Binary-Strict-GP|R(100)|0|NA|NA|NA|NA|
|Ours - Binary-Strict-GP|NLL@20|0|NA|NA|NA|NA|
|Ours - Binary-Strict-GP|Brier@20|0|NA|NA|NA|NA|
|Ours - HyperBO|AURC|0|NA|NA|NA|NA|
|Ours - HyperBO|R(100)|0|NA|NA|NA|NA|
|Ours - HyperBO|NLL@20|0|NA|NA|NA|NA|
|Ours - HyperBO|Brier@20|0|NA|NA|NA|NA|
|Ours - ATSLG|AURC|0|NA|NA|NA|NA|
|Ours - ATSLG|R(100)|0|NA|NA|NA|NA|
|Ours - ATSLG|NLL@20|0|NA|NA|NA|NA|
|Ours - ATSLG|Brier@20|0|NA|NA|NA|NA|
|U1_v2 - Ours|AURC|0|NA|NA|NA|NA|
|U1_v2 - Ours|R(100)|0|NA|NA|NA|NA|
|U1_v2 - Ours|NLL@20|0|NA|NA|NA|NA|
|U1_v2 - Ours|Brier@20|0|NA|NA|NA|NA|

## AURC Holm

- full_m6  Ours - CM-SPGP  B = 5, p = 0.0625, Holm = 0.125, resolution sufficient = False, full protocol = True
- single_source_mismatch  U1_v2 - Ours  B = 5, p = 0.0625, Holm = 0.125, resolution sufficient = False, full protocol = True

max_error = 1.56319e-13, nonfinite = 0, rss_leak = 0

paid_feedback_hash = `819848810065213631e1e329b650d6cfe1eeed0ddbc10edc67690c29884b0cd8`
