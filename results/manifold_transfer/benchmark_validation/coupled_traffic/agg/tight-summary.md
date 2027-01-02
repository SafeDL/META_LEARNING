# P3-3 MetaDrive

## Blind admission

|Scene / ADS|Hits / 150|Background contacts|Offroad without collision|Decision|
|---|---:|---:|---:|---|
|H1/CCPPO|28|0|0|— collision count|
|H1/CL-PPO|26|0|1|— collision count|
|H1/PPO-MD|15|0|1|Admitted|
|H1/Macro-DQN|67|0|0|— collision count|
|H1/COptiDICE|140|0|0|— collision count|
|H1/Frenet-Lattice|0|0|0|— collision count|
|H1/CBF-QP|8|0|0|Admitted|
|H1/IDM-MD|80|0|0|— collision count|
|H2/CCPPO|17|0|1|Admitted|
|H2/CL-PPO|12|0|0|Admitted|
|H2/PPO-MD|8|0|0|Admitted|
|H2/Macro-DQN|13|0|17|— noncollision offroad|
|H2/COptiDICE|41|0|1|— collision count|
|H2/Frenet-Lattice|16|0|0|Admitted|
|H2/CBF-QP|12|0|0|Admitted|
|H2/IDM-MD|49|0|0|— collision count|

## Paired comparisons

Differences subtract the comparator from Ours. Smaller NLL and Brier are better. HyperBO receives paid RSS. All other arms receive collision bits. Forecasts after query 20 use the same 1,100 held-out cases. AURC averages cumulative recall at queries 21–180.

Each ADS block averages scene means over five paired seeds. Intervals use 10,000 paired block draws. Two-sided exact tests assume exchangeable signs under zero effect. Holm adjustment is within each metric. W/T/L counts tasks. Dashes indicate undefined values.

|Metric|Comparator|ADS|Ours|Reference|Difference|95% CI|p|Holm p|W/T/L|
|---|---|---:|---:|---:|---:|---|---:|---:|---|
|AURC|CM-SPGP|5|0.43766|0.432761|0.00489895|-0.0132994, 0.0209646|0.625|1|3/0/4|
|AURC|embed_only|5|0.43766|0.447935|-0.0102743|-0.0233552, 0.00235644|0.25|0.75|1/0/6|
|AURC|Binary-Strict-GP|5|0.43766|0.360252|0.0774086|0.0541295, 0.103714|0.0625|0.3125|6/0/1|
|AURC|HyperBO|5|0.43766|0.435415|0.00224525|-0.0270345, 0.031525|0.6875|1|4/0/3|
|AURC|ATSLG|5|0.43766|0.384201|0.0534592|0.0195072, 0.0969705|0.0625|0.3125|6/0/1|
|R(100)|CM-SPGP|5|0.467741|0.456342|0.0113993|-0.00738517, 0.0289428|0.3125|0.75|4/0/3|
|R(100)|embed_only|5|0.467741|0.477886|-0.0101444|-0.024746, -0.000236558|0.25|0.75|2/0/5|
|R(100)|Binary-Strict-GP|5|0.467741|0.376535|0.0912067|0.068385, 0.11882|0.0625|0.3125|6/0/1|
|R(100)|HyperBO|5|0.467741|0.467009|0.000732127|-0.0348004, 0.0365982|1|1|4/0/3|
|R(100)|ATSLG|5|0.467741|0.408591|0.0591507|0.0235899, 0.113331|0.0625|0.3125|6/0/1|
|R_UU(100)|CM-SPGP|5|0.492832|0.475261|0.0175713|-0.0102193, 0.0479636|0.3125|0.9375|5/1/1|
|R_UU(100)|embed_only|5|0.492832|0.492665|0.000167717|-0.0292906, 0.0262153|1|1|4/1/2|
|R_UU(100)|Binary-Strict-GP|5|0.492832|0.379123|0.11371|0.0723391, 0.160742|0.0625|0.3125|6/0/1|
|R_UU(100)|HyperBO|5|0.492832|0.512708|-0.0198761|-0.0820944, 0.0423422|0.5625|1|2/0/5|
|R_UU(100)|ATSLG|5|0.492832|0.458191|0.0346411|0.00845182, 0.0633116|0.125|0.5|6/0/1|
|Cluster@100|CM-SPGP|5|0.781667|0.815|-0.0333333|-0.12, 0.02|1|1|1/5/1|
|Cluster@100|embed_only|5|0.781667|0.703333|0.0783333|0.005, 0.206667|0.25|0.75|3/4/0|
|Cluster@100|Binary-Strict-GP|5|0.781667|0.46|0.321667|0.14, 0.475|0.125|0.625|6/1/0|
|Cluster@100|HyperBO|5|0.781667|0.626667|0.155|-0.01, 0.373333|0.5|1|2/4/1|
|Cluster@100|ATSLG|5|0.781667|0.593333|0.188333|-0.005, 0.381667|0.1875|0.75|5/1/1|
|NLL@20|CM-SPGP|5|0.24156|0.260753|-0.019193|-0.0230598, -0.0152073|0.0625|0.3125|6/0/1|
|NLL@20|embed_only|5|0.24156|0.276775|-0.0352151|-0.0416567, -0.0286106|0.0625|0.3125|7/0/0|
|NLL@20|Binary-Strict-GP|5|0.24156|0.332725|-0.0911647|-0.106353, -0.0748624|0.0625|0.3125|7/0/0|
|NLL@20|HyperBO|5|0.24156|0.28879|-0.0472298|-0.058396, -0.037067|0.0625|0.3125|7/0/0|
|NLL@20|ATSLG|5|0.24156|0.400317|-0.158757|-0.173058, -0.144456|0.0625|0.3125|7/0/0|
|Brier@20|CM-SPGP|5|0.067888|0.0708615|-0.00297349|-0.00491424, -0.00103274|0.0625|0.3125|5/0/2|
|Brier@20|embed_only|5|0.067888|0.0735837|-0.00569562|-0.00843961, -0.00240293|0.125|0.3125|5/0/2|
|Brier@20|Binary-Strict-GP|5|0.067888|0.089246|-0.021358|-0.0273554, -0.0143219|0.0625|0.3125|6/0/1|
|Brier@20|HyperBO|5|0.067888|0.0801317|-0.0122436|-0.016818, -0.0079656|0.0625|0.3125|7/0/0|
|Brier@20|ATSLG|5|0.067888|0.118053|-0.050165|-0.0555485, -0.0447814|0.0625|0.3125|7/0/0|
