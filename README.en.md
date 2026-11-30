# SCIV

> SCIV: Unveiling the pivotal cell types involved in variant function regulation at a single-cell resolution

![overview.png](docs/source/img/overview.png)

We propose SCIV, a method integrating cell cluster-type correction with a weighted seed-based random walk. By eliminating substantial noise from seed cells, SCIV enables the efficient enrichment of causal variants within cells of interest.

> SCIV tutorial: https://sciv.readthedocs.io/en/latest/

> Reproduction of SCIV: https://github.com/YuZhengM/sciv_reproducibility

> SCIV embedded scVMAP website: https://bio.liclab.net/scvmap/

## Install SCIV

```shell
conda create --name sciv python=3.12
conda activate sciv
pip install sciv
```

## Use SCIV

```python
import sciv

sc_atac = sciv.fl.read_h5ad(file="/path/sc_atac_file.h5ad")
variant_column_map: dict = {0: "chr", 1: "position", 3: "rsId", 4: "pp"}
variants, trait_info = sciv.fl.read_variants("/path/variant_base_path", column_map=variant_column_map)

# run
trs = sciv.ml.trs(
    adata=sc_atac,
    variants=variants,
    trait_info=trait_info,
    save_path="./result",
    model_dir="./result/poisson_vi",
    is_file_exist_loading=True
)

print(trs)

```
