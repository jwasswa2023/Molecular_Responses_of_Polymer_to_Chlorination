"""Figure 1 source-table analysis for polymer chlorination.
Recovered from original Plastics_New.ipynb cells 17, 11 and 133.
The historical calculations are preserved, excluding older figures.
The five final plotting tables are assembled from these analyses.
Run: python 01_analyze_molecular_landscape.py --study /path/to/study
Required inputs: CLEANED_INPUTS/*.csv, FINAL_*.csv, ALL_CLASSES.csv.
"""
from pathlib import Path
import argparse
import os
import re
import warnings
import numpy as np
import pandas as pd

def display(value):
    print(value)

def analyze_sharing(study, source):
    INPUT_DIR = study / "CLEANED_INPUTS"
    # 4. FILE MAP
    # ============================================================

    FILES = {

        "TPU_Ester":
            "ESTER_2_quant.csv",

        "TPU_Ether":
            "Ether_2_quant_v2.csv",

        "TPU_Hard":
            "Hard_quant_v2.csv",

        "PET":
            "PET_2_quant_V2.csv",

        "PCL":
            "PCL_2_quant_v2.csv",

        "PA6":
            "PA6_2_quantv2.csv",

        "PS":
            "PS_2_quant_V2.csv",

        "PE":
            "PE_2_quant_V2.csv",

        "PP":
            "PP_2_quant_V2.csv",

        "PVC":
            "PVC_2_quant_v2.csv"
    }


    POLYMER_ORDER = [

        "TPU_Ester",
        "TPU_Ether",
        "TPU_Hard",
        "PET",
        "PCL",
        "PA6",
        "PS",
        "PE",
        "PP",
        "PVC"
    ]


    # ============================================================
    # 5. SPECIAL QC REPLICATE RULES
    # ============================================================

    SPECIAL_REPLICATES = {

        ("PE", "chlorination"):
            [
                "Chloro_1",
                "Chloro_2"
            ],

        ("TPU_Hard", "chlorination"):
            [
                "Chloro_1",
                "Chloro_3"
            ],

        ("PCL", "hydrolysis"):
            [
                "Hydro_2",
                "Hydro_3"
            ]
    }


    # ============================================================
    # 6. TOLERANCE SETTINGS
    # ============================================================

    TOLERANCE_SETTINGS = [

        {
            "label":
                "3ppm_0.05min",

            "ppm":
                3,

            "rt":
                0.05
        },

        {
            "label":
                "5ppm_0.05min",

            "ppm":
                5,

            "rt":
                0.05
        },

        {
            "label":
                "5ppm_0.10min",

            "ppm":
                5,

            "rt":
                0.10
        },

        {
            "label":
                "10ppm_0.10min",

            "ppm":
                10,

            "rt":
                0.10
        }
    ]


    # ============================================================
    # 7. HELPER FUNCTIONS
    # ============================================================

    def find_chloro_cols(df):

        cols = []

        for col in df.columns:

            low = str(col).lower()

            if (
                "chloro" in low
                or "cholor" in low
                or "chlor_" in low
            ):

                if (
                    "avg" not in low
                    and "original_excluded" not in low
                    and "qc_status" not in low
                ):

                    cols.append(col)

        return cols



    def find_hydro_cols(df):

        cols = []

        for col in df.columns:

            low = str(col).lower()

            if "hydro" in low:

                if (
                    "avg" not in low
                    and "original_excluded" not in low
                    and "qc_status" not in low
                ):

                    cols.append(col)

        return cols



    def get_replicates(
        df,
        polymer
    ):

        hydro_cols = find_hydro_cols(df)

        chloro_cols = find_chloro_cols(df)


        if (
            polymer,
            "hydrolysis"
        ) in SPECIAL_REPLICATES:

            hydro_cols = SPECIAL_REPLICATES[
                (
                    polymer,
                    "hydrolysis"
                )
            ]


        if (
            polymer,
            "chlorination"
        ) in SPECIAL_REPLICATES:

            chloro_cols = SPECIAL_REPLICATES[
                (
                    polymer,
                    "chlorination"
                )
            ]


        return (
            hydro_cols,
            chloro_cols
        )



    def define_presence(
        df,
        replicate_columns
    ):

        X = (
            df[
                replicate_columns
            ]

            .apply(
                pd.to_numeric,
                errors="coerce"
            )

            .fillna(0)
        )


        n_rep = len(
            replicate_columns
        )


        if n_rep == 3:

            required = 2

        elif n_rep == 2:

            required = 2

        else:

            raise ValueError(
                f"Unexpected replicate count: {n_rep}"
            )


        return (
            (X > 0).sum(axis=1)
            >= required
        )


    # ============================================================
    # 8. BUILD MASTER REPRODUCIBLE FEATURE TABLE
    # ============================================================
    #
    # This is done only once.
    #
    # Consensus matching is then rerun under each tolerance.
    #
    # ============================================================

    all_features = []


    for polymer in POLYMER_ORDER:

        file_path = (
            INPUT_DIR
            / FILES[polymer]
        )


        if not file_path.exists():

            raise FileNotFoundError(
                file_path
            )


        df = pd.read_csv(
            file_path
        )


        mz = pd.to_numeric(
            df[
                "row m/z"
            ],
            errors="coerce"
        )


        rt = pd.to_numeric(
            df[
                "row retention time"
            ],
            errors="coerce"
        )


        hydro_cols, chloro_cols = (
            get_replicates(
                df,
                polymer
            )
        )


        hydro_present = (
            define_presence(
                df,
                hydro_cols
            )
        )


        chloro_present = (
            define_presence(
                df,
                chloro_cols
            )
        )


        reproducible = (
            hydro_present
            |
            chloro_present
        )


        temp = pd.DataFrame({

            "polymer":
                polymer,

            "mz":
                mz,

            "rt":
                rt,

            "hydro_present":
                hydro_present,

            "chloro_present":
                chloro_present
        })


        temp = temp[
            reproducible
        ].copy()


        temp = temp.dropna(
            subset=[
                "mz",
                "rt"
            ]
        )


        temp = temp.drop_duplicates(
            subset=[
                "mz",
                "rt"
            ]
        )


        all_features.append(
            temp
        )


    FEATURES = pd.concat(
        all_features,
        ignore_index=True
    )


    print(
        "\nTotal reproducible feature observations:"
    )

    print(
        f"{len(FEATURES):,}"
    )


    # ============================================================
    # 9. CONSENSUS MATCHING FUNCTION
    # ============================================================

    def build_consensus(
        features,
        mz_ppm,
        rt_tol
    ):

        features_sorted = (

            features

            .sort_values(
                [
                    "mz",
                    "rt"
                ]
            )

            .reset_index(
                drop=True
            )
        )


        clusters = []


        for idx, row in features_sorted.iterrows():

            mz_i = row[
                "mz"
            ]

            rt_i = row[
                "rt"
            ]

            polymer_i = row[
                "polymer"
            ]


            best_cluster = None

            best_score = None


            for j, cluster in enumerate(
                clusters
            ):

                # No duplicate feature from same polymer
                # in one consensus cluster.

                if polymer_i in cluster[
                    "polymers"
                ]:

                    continue


                mz_center = cluster[
                    "mz_center"
                ]

                rt_center = cluster[
                    "rt_center"
                ]


                ppm_error = (

                    abs(
                        mz_i
                        -
                        mz_center
                    )

                    /
                    mz_center

                    *
                    1e6
                )


                rt_error = abs(
                    rt_i
                    -
                    rt_center
                )


                if (
                    ppm_error <= mz_ppm
                    and
                    rt_error <= rt_tol
                ):

                    normalized_distance = (

                        ppm_error
                        /
                        mz_ppm

                        +

                        rt_error
                        /
                        rt_tol
                    )


                    if (
                        best_score is None
                        or
                        normalized_distance
                        <
                        best_score
                    ):

                        best_score = (
                            normalized_distance
                        )

                        best_cluster = j


            # ----------------------------------------------------
            # Create new cluster
            # ----------------------------------------------------

            if best_cluster is None:

                clusters.append({

                    "mz_values": [
                        mz_i
                    ],

                    "rt_values": [
                        rt_i
                    ],

                    "polymers": {
                        polymer_i
                    },

                    "mz_center":
                        mz_i,

                    "rt_center":
                        rt_i
                })


            # ----------------------------------------------------
            # Add to existing cluster
            # ----------------------------------------------------

            else:

                cluster = clusters[
                    best_cluster
                ]


                cluster[
                    "mz_values"
                ].append(
                    mz_i
                )


                cluster[
                    "rt_values"
                ].append(
                    rt_i
                )


                cluster[
                    "polymers"
                ].add(
                    polymer_i
                )


                cluster[
                    "mz_center"
                ] = np.median(
                    cluster[
                        "mz_values"
                    ]
                )


                cluster[
                    "rt_center"
                ] = np.median(
                    cluster[
                        "rt_values"
                    ]
                )


        # --------------------------------------------------------
        # Convert to dataframe
        # --------------------------------------------------------

        rows = []


        for consensus_id, cluster in enumerate(
            clusters
        ):

            polymers = sorted(
                cluster[
                    "polymers"
                ]
            )


            temp = {

                "consensus_id":
                    consensus_id,

                "mz":
                    cluster[
                        "mz_center"
                    ],

                "rt":
                    cluster[
                        "rt_center"
                    ],

                "n_polymers":
                    len(
                        polymers
                    ),

                "polymers":
                    ";".join(
                        polymers
                    )
            }


            for polymer in POLYMER_ORDER:

                temp[
                    polymer
                ] = (
                    polymer
                    in
                    cluster[
                        "polymers"
                    ]
                )


            rows.append(
                temp
            )


        return pd.DataFrame(
            rows
        )


    # ============================================================

    CONSENSUS = build_consensus(FEATURES, mz_ppm=5, rt_tol=0.10)
    CONSENSUS.to_csv(source / "baseline_consensus_5ppm_0.10min.csv", index=False)
    MATRIX = CONSENSUS[["consensus_id", *POLYMER_ORDER, "n_polymers"]]
    MATRIX.to_csv(source / "Figure1A_feature_presence_matrix.csv", index=False)
    INTER = MATRIX.groupby(POLYMER_ORDER, dropna=False).size().reset_index(name="size")
    INTER["members"] = INTER.apply(lambda row: tuple(p for p in POLYMER_ORDER if row[p]), axis=1)
    INTER["degree"] = INTER["members"].map(len)
    INTER = INTER.sort_values("size", ascending=False).head(18)
    INTER.to_csv(source / "Figure1A_top_intersections.csv", index=False)
    rows = []
    for p in POLYMER_ORDER:
        n = int(MATRIX[p].sum())
        unique = int((MATRIX[p] & MATRIX.n_polymers.eq(1)).sum())
        rows.append(dict(polymer=p, total_features=n, polymer_specific_features=unique,
                         polymer_specific_percent=100*unique/n))
    pd.DataFrame(rows).to_csv(source / "Figure1B_polymer_specificity.csv", index=False)


def analyze_elemental(study, source):
    STUDY_DIR = study
    # 4. POLYMER ORDER
    # ============================================================

    POLYMER_ORDER = [

        "TPU_Ester",
        "TPU_Ether",
        "TPU_Hard",
        "PET",
        "PCL",
        "PA6",
        "PS",
        "PE",
        "PP",
        "PVC"
    ]


    # ============================================================
    # 5. QUANTITATIVE FILES FOR PANEL A
    # ============================================================

    QUANT_FILES = {

        "TPU_Ester":
            "ESTER_2_quant.csv",

        "TPU_Ether":
            "Ether_2_quant_v2.csv",

        "TPU_Hard":
            "Hard_quant_v2.csv",

        "PET":
            "PET_2_quant_V2.csv",

        "PCL":
            "PCL_2_quant_v2.csv",

        "PA6":
            "PA6_2_quantv2.csv",

        "PS":
            "PS_2_quant_V2.csv",

        "PE":
            "PE_2_quant_V2.csv",

        "PP":
            "PP_2_quant_V2.csv",

        "PVC":
            "PVC_2_quant_v2.csv"
    }


    # ============================================================
    # 6. FINAL FORMULA FILES FOR PANEL B
    # ============================================================

    FINAL_FILES = {

        "TPU_Ester":
            "FINAL_ESTER.csv",

        "TPU_Ether":
            "FINAL_ETHER.csv",

        "TPU_Hard":
            "FINAL_HARD.csv",

        "PET":
            "FINAL_PET.csv",

        "PCL":
            "FINAL_PCL.csv",

        "PA6":
            "FINAL_PA6.csv",

        "PS":
            "FINAL_PS.csv",

        "PE":
            "FINAL_PE.csv",

        "PP":
            "FINAL_PP.csv",

        "PVC":
            "FINAL_PVC.csv"
    }


    # ============================================================
    # 8. SPECIAL QC REPLICATE RULES
    # ============================================================

    SPECIAL_REPLICATES = {

        # PE chlorination
        ("PE", "chlorination"):
            [
                "Chloro_1",
                "Chloro_2"
            ],

        # TPU Hard chlorination
        ("TPU_Hard", "chlorination"):
            [
                "Chloro_1",
                "Chloro_3"
            ],

        # PCL hydrolysis
        ("PCL", "hydrolysis"):
            [
                "Hydro_2",
                "Hydro_3"
            ]
    }


    # ============================================================
    # 9. FIND CHLORINATION COLUMNS
    # ============================================================

    def find_chloro_cols(df):

        cols = []

        for col in df.columns:

            low = str(col).lower()

            if (
                "chloro" in low
                or "cholor" in low
                or "chlor_" in low
            ):

                if (
                    "avg" not in low
                    and "original_excluded" not in low
                    and "qc_status" not in low
                ):

                    cols.append(col)

        return cols


    # ============================================================
    # 10. FIND HYDROLYSIS COLUMNS
    # ============================================================

    def find_hydro_cols(df):

        cols = []

        for col in df.columns:

            low = str(col).lower()

            if "hydro" in low:

                if (
                    "avg" not in low
                    and "original_excluded" not in low
                    and "qc_status" not in low
                ):

                    cols.append(col)

        return cols


    # ============================================================
    # 11. GET GENUINE REPLICATES
    # ============================================================

    def get_replicates(
        df,
        polymer
    ):

        hydro_cols = find_hydro_cols(df)
        chloro_cols = find_chloro_cols(df)

        hydro_key = (
            polymer,
            "hydrolysis"
        )

        chloro_key = (
            polymer,
            "chlorination"
        )

        if hydro_key in SPECIAL_REPLICATES:

            hydro_cols = SPECIAL_REPLICATES[
                hydro_key
            ]

        if chloro_key in SPECIAL_REPLICATES:

            chloro_cols = SPECIAL_REPLICATES[
                chloro_key
            ]

        return (
            hydro_cols,
            chloro_cols
        )


    # ============================================================
    # 12. DEFINE REPRODUCIBLE PRESENCE
    # ============================================================

    def define_presence(
        df,
        replicate_columns
    ):

        X = (
            df[
                replicate_columns
            ]
            .apply(
                pd.to_numeric,
                errors="coerce"
            )
            .fillna(0)
        )

        n_rep = len(
            replicate_columns
        )

        if n_rep == 3:

            required = 2

        elif n_rep == 2:

            required = 2

        else:

            raise ValueError(
                f"Unexpected replicate count: {n_rep}"
            )

        return (
            (X > 0).sum(axis=1)
            >= required
        )


    # ============================================================
    # 15. MOLECULAR FORMULA PARSER
    # ============================================================

    ELEMENT_PATTERN = re.compile(
        r"([A-Z][a-z]?)(\d*)"
    )


    def parse_formula(
        formula
    ):

        if pd.isna(
            formula
        ):

            return {}

        formula = str(
            formula
        ).strip()

        if formula == "":

            return {}

        counts = {}

        for element, number in ELEMENT_PATTERN.findall(
            formula
        ):

            if number == "":

                count = 1

            else:

                try:

                    count = int(
                        number
                    )

                except:

                    count = 1

            counts[element] = (
                counts.get(
                    element,
                    0
                )
                +
                count
            )

        return counts


    # ============================================================
    # 16. FORMULA CATEGORIES
    # ============================================================

    FORMULA_CATEGORIES = [

        "CHO",
        "CHON",
        "CHOS",
        "CHOP",
        "CHONS",
        "CHONP",
        "CH",
        "Cl-containing",
        "Other"
    ]


    # ============================================================
    # 17. FORMULA CLASSIFIER
    # ============================================================

    def classify_formula(
        formula
    ):

        counts = parse_formula(
            formula
        )

        if len(
            counts
        ) == 0:

            return "Other"

        elements = set(
            counts.keys()
        )

        if "Cl" in elements:

            return "Cl-containing"

        if elements == {
            "C",
            "H",
            "O"
        }:

            return "CHO"

        elif elements == {
            "C",
            "H",
            "O",
            "N"
        }:

            return "CHON"

        elif elements == {
            "C",
            "H",
            "O",
            "S"
        }:

            return "CHOS"

        elif elements == {
            "C",
            "H",
            "O",
            "P"
        }:

            return "CHOP"

        elif elements == {
            "C",
            "H",
            "O",
            "N",
            "S"
        }:

            return "CHONS"

        elif elements == {
            "C",
            "H",
            "O",
            "N",
            "P"
        }:

            return "CHONP"

        elif elements == {
            "C",
            "H"
        }:

            return "CH"

        else:

            return "Other"


    # ============================================================
    # 18. LOAD PANEL B DATA
    # ============================================================

    FORMULA_DATA = {}

    formula_summary_rows = []


    for polymer in POLYMER_ORDER:

        file_path = (
            STUDY_DIR
            / FINAL_FILES[polymer]
        )

        if not file_path.exists():

            raise FileNotFoundError(
                f"Missing file:\n{file_path}"
            )

        df = pd.read_csv(
            file_path
        )

        if "molecularFormula" not in df.columns:

            raise ValueError(
                f"{polymer}: 'molecularFormula' missing."
            )

        hydro_cols, chloro_cols = (
            get_replicates(
                df,
                polymer
            )
        )

        hydro_present = (
            define_presence(
                df,
                hydro_cols
            )
        )

        chloro_present = (
            define_presence(
                df,
                chloro_cols
            )
        )

        df[
            "formula_class"
        ] = (

            df[
                "molecularFormula"
            ]
            .apply(
                classify_formula
            )
        )

        hydro_counts = (

            df.loc[
                hydro_present,
                "formula_class"
            ]

            .value_counts()

            .reindex(
                FORMULA_CATEGORIES,
                fill_value=0
            )
        )

        chloro_counts = (

            df.loc[
                chloro_present,
                "formula_class"
            ]

            .value_counts()

            .reindex(
                FORMULA_CATEGORIES,
                fill_value=0
            )
        )

        formula_df = pd.DataFrame({

            "formula_class":
                FORMULA_CATEGORIES,

            "Hydrolysis":
                hydro_counts.values,

            "Chlorination":
                chloro_counts.values
        })

        FORMULA_DATA[
            polymer
        ] = formula_df

        for category in FORMULA_CATEGORIES:

            formula_summary_rows.append({

                "polymer":
                    polymer,

                "formula_class":
                    category,

                "hydrolysis_count":
                    int(
                        hydro_counts[
                            category
                        ]
                    ),

                "chlorination_count":
                    int(
                        chloro_counts[
                            category
                        ]
                    )
            })


    # ============================================================
    # 19. PANEL B SUMMARY
    # ============================================================

    FORMULA_SUMMARY = pd.DataFrame(
        formula_summary_rows
    )


    for treatment in ("hydrolysis", "chlorination"):
        count = treatment + "_count"
        FORMULA_SUMMARY[treatment + "_percent"] = 100 * FORMULA_SUMMARY[count] / FORMULA_SUMMARY.groupby("polymer")[count].transform("sum")
    FORMULA_SUMMARY.to_csv(source / "Figure1C_elemental_composition.csv", index=False)


def analyze_classes(study, source):
    INPUT_FILE = study / "ALL_CLASSES.csv"
    OUTPUT_DIR = source / "supporting_audits"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # 3. CHECK INPUT
    # ======================================================================

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"""
    Could not find:

    {INPUT_FILE}

    Place ALL_CLASSES.csv directly in:

    {STUDY_DIR}
    """
        )


    # ======================================================================
    # 4. LOAD DATA
    # ======================================================================

    df = pd.read_csv(
        INPUT_FILE
    )


    print("=" * 110)
    print("POLYMER CHEMICAL CLASS LANDSCAPE")
    print("=" * 110)

    print(
        f"Input: {INPUT_FILE}"
    )

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Columns: {df.columns.tolist()}"
    )


    # ======================================================================
    # 5. REQUIRED COLUMNS
    # ======================================================================

    required_columns = [
        "PLASTIC",
        "CLASS"
    ]


    missing_columns = [
        col
        for col in required_columns
        if col not in df.columns
    ]


    if len(
        missing_columns
    ) > 0:

        raise KeyError(
            f"""
    Missing required columns:

    {missing_columns}

    Available columns:

    {df.columns.tolist()}
    """
        )


    # ======================================================================
    # 6. CLEAN PLASTIC NAMES
    # ======================================================================

    df["PLASTIC"] = (
        df["PLASTIC"]
        .astype(str)
        .str.strip()
    )


    PLASTIC_NAME_MAP = {

        "TPU_ESTER": "TPU_Ester",
        "TPU_Ester": "TPU_Ester",
        "ESTER": "TPU_Ester",

        "TPU_ETHER": "TPU_Ether",
        "TPU_Ether": "TPU_Ether",
        "ETHER": "TPU_Ether",

        "TPU_HARD": "TPU_Hard",
        "TPU_Hard": "TPU_Hard",
        "HARD": "TPU_Hard",

        "PET": "PET",
        "PCL": "PCL",
        "PA6": "PA6",
        "PS": "PS",
        "PE": "PE",
        "PP": "PP",
        "PVC": "PVC"
    }


    df["PLASTIC_DISPLAY"] = (
        df["PLASTIC"]
        .map(
            PLASTIC_NAME_MAP
        )
        .fillna(
            df["PLASTIC"]
        )
    )


    PLASTIC_ORDER = [

        "TPU_Ester",
        "TPU_Ether",
        "TPU_Hard",

        "PET",
        "PCL",
        "PA6",

        "PS",
        "PE",
        "PP",
        "PVC"
    ]


    # ======================================================================
    # 7. CLEAN CLASS NAMES
    # ======================================================================

    df["CLASS_RAW"] = (
        df["CLASS"]
        .astype(str)
        .str.strip()
    )


    # ======================================================================
    # 8. BROAD CLASSES EXCLUDED FROM MAIN FIGURE
    # ======================================================================

    EXCLUDED_PATTERNS = [

        "steroid",
        "androgen",
        "estrane",

        "peptide",
        "oligopeptide",
        "depsipeptide",

        "amino acids and derivatives",
        "alpha amino acids and derivatives",

        "terpenoid",
        "prenol",

        "azobenzene"
    ]


    def is_excluded_class(
        class_name
    ):

        text = str(
            class_name
        ).lower()


        return any(
            pattern in text
            for pattern in EXCLUDED_PATTERNS
        )


    df[
        "EXCLUDED_FROM_MAIN_FIGURE"
    ] = df[
        "CLASS_RAW"
    ].apply(
        is_excluded_class
    )


    # ======================================================================
    # 9. CURATED CLASS MAPPING
    # ======================================================================

    def map_polymer_class(
        class_name
    ):

        raw = str(
            class_name
        ).strip()


        s = raw.lower()


        # ==================================================================
        # ESTERS / CARBOXYLIC ACIDS
        # ==================================================================

        if "fatty acid methyl ester" in s:

            return "Fatty acid esters"


        if "fatty acid ester" in s:

            return "Fatty acid esters"


        # ------------------------------------------------------------------
        # NEW:
        # Medium-chain fatty acids
        # ------------------------------------------------------------------

        if "medium-chain fatty acid" in s:

            return "Carboxylic acids"


        # ------------------------------------------------------------------
        # NEW:
        # Enoate esters
        # ------------------------------------------------------------------

        if "enoate ester" in s:

            return "Carboxylic acid esters"


        if "benzoic acid ester" in s:

            return "Benzoic acid esters"


        if "phenol ester" in s:

            return "Phenol esters"


        if "carboxylic acid ester" in s:

            return "Carboxylic acid esters"


        if "dicarboxylic acid" in s:

            return "Dicarboxylic acids & derivatives"


        if "tricarboxylic acid" in s:

            return "Tricarboxylic acids & derivatives"


        if (
            "carboxylic acid" in s
            and
            "amide" not in s
            and
            "ester" not in s
        ):

            return "Carboxylic acids"


        # ==================================================================
        # ETHERS / POLYETHERS
        # ==================================================================

        if "polyethylene glycol" in s:

            return "Polyethylene glycols (PEGs)"


        if "dialkyl ether" in s:

            return "Dialkyl ethers"


        # ------------------------------------------------------------------
        # NEW:
        # Anisoles are aromatic ethers.
        # Place BEFORE general phenolic rules.
        # ------------------------------------------------------------------

        if "anisole" in s:

            return "Phenol ethers"


        if "phenol ether" in s:

            return "Phenol ethers"


        # ==================================================================
        # AMIDES / LACTAMS / N-CONTAINING
        # ==================================================================

        if "caprolactam" in s:

            return "Caprolactams"


        if "anilide" in s:

            return "Anilides"


        if "n-acyl amine" in s:

            return "N-acyl amines"


        if "secondary carboxylic acid amide" in s:

            return "Carboxylic acid amides"


        if (
            "carboxylic acid amide" in s
            and
            "secondary" not in s
        ):

            return "Carboxylic acid amides"


        if "1,2-aminoalcohol" in s:

            return "Aminoalcohols"


        if "aminoalcohol" in s:

            return "Aminoalcohols"


        if "alkanolamine" in s:

            return "Alkanolamines"


        if (
            s == "amines"
            or
            s.endswith(" amines")
            or
            "primary amine" in s
            or
            "secondary amine" in s
        ):

            return "Amines"


        if "hydroxamic acid" in s:

            return "Hydroxamic acids"


        if "morpholine" in s:

            return "Morpholines"


        # ==================================================================
        # CARBAMATE / URETHANE / UREA
        # ==================================================================

        if "carbamate" in s:

            return "Carbamates"


        if "urethane" in s:

            return "Carbamates / urethane-like"


        if (
            s == "ureas"
            or
            "substituted urea" in s
        ):

            return "Ureas"


        # ==================================================================
        # HYDROCARBONS
        # ==================================================================

        if "polycyclic hydrocarbon" in s:

            return "Polycyclic hydrocarbons"


        if "branched unsaturated hydrocarbon" in s:

            return "Branched unsaturated hydrocarbons"


        if "cyclic olefin" in s:

            return "Cyclic olefins"


        if (
            "alkane" in s
            or
            "alkene" in s
            or
            "aliphatic hydrocarbon" in s
        ):

            return "Aliphatic hydrocarbons"


        # ==================================================================
        # AROMATIC / PHENOLIC CHEMISTRY
        # ==================================================================

        # ------------------------------------------------------------------
        # NEW:
        # Broad Benzenoids assignment
        # ------------------------------------------------------------------

        if s == "benzenoids":

            return "Benzene & substituted derivatives"


        if "benzene and substituted derivatives" in s:

            return "Benzene & substituted derivatives"


        if "benzene derivative" in s:

            return "Benzene & substituted derivatives"


        # ------------------------------------------------------------------
        # NEW:
        # Benzoyl derivatives
        # Keep separate because it represents carbonyl-substituted
        # aromatic chemistry.
        # ------------------------------------------------------------------

        if "benzoyl derivative" in s:

            return "Benzoyl derivatives"


        # ------------------------------------------------------------------
        # NEW:
        # Indanes
        # ------------------------------------------------------------------

        if s == "indanes" or "indane" in s:

            return "Indanes"


        if "indanone" in s:

            return "Indanones"


        if "cyclohexenone" in s:

            return "Cyclohexenones"


        # ------------------------------------------------------------------
        # NEW:
        # Specific phenolic/benzenoid ontology class.
        # Must occur before generic phenol rule.
        # ------------------------------------------------------------------

        if "1-hydroxy-2-unsubstituted benzenoid" in s:

            return "Phenolic compounds"


        if (
            "phenol" in s
            and
            "phenol ether" not in s
            and
            "phenol ester" not in s
        ):

            return "Phenolic compounds"


        # ==================================================================
        # FATTY / LONG-CHAIN ORGANICS
        # ==================================================================

        if (
            "fatty acyl" in s
            and
            "fatty acid ester" not in s
        ):

            return "Fatty acyls"


        if "fatty alcohol" in s:

            return "Fatty alcohols"


        # ==================================================================
        # ALCOHOLS
        # ==================================================================

        if (
            "secondary alcohol" in s
            or
            "primary alcohol" in s
            or
            s == "alcohols"
        ):

            return "Alcohols"


        # ==================================================================
        # CARBONYL CHEMISTRY
        # ==================================================================

        # ------------------------------------------------------------------
        # NEW:
        # Broad Carbonyl compounds class
        # ------------------------------------------------------------------

        if s == "carbonyl compounds":

            return "Carbonyl compounds"


        if (
            "aldehyde" in s
            and
            "carbox" not in s
        ):

            return "Aldehydes"


        if (
            "ketone" in s
            and
            "indanone" not in s
            and
            "cyclohexenone" not in s
        ):

            return "Ketones"


        # ==================================================================
        # ORGANOPHOSPHORUS
        # ==================================================================

        if (
            "organophosphate" in s
            or
            "phosphate ester" in s
            or
            "phosphoric acid ester" in s
        ):

            return "Organophosphate esters"


        # ==================================================================
        # PHTHALATE / TEREPHTHALATE
        # ==================================================================

        if (
            "phthalate" in s
            or
            "phthalic acid ester" in s
        ):

            return "Phthalate-related esters"


        if (
            "terephthalate" in s
            or
            "terephthalic acid" in s
        ):

            return "Terephthalate-related compounds"


        # ==================================================================
        # CHLORINATED ORGANIC CHEMISTRY
        # ==================================================================

        # ------------------------------------------------------------------
        # NEW:
        # Aryl chlorides
        # Particularly relevant to chlorination-associated chemistry.
        # ------------------------------------------------------------------

        if "aryl chloride" in s:

            return "Chlorinated aromatic compounds"


        if (
            "organochlor" in s
            or
            "chlorinated hydrocarbon" in s
            or
            "chlorinated organic" in s
        ):

            return "Chlorinated organic compounds"


        # ==================================================================
        # HEXOSES
        # ==================================================================

        if "hexose" in s:

            return "Hexoses"


        return np.nan


    # ======================================================================
    # 10. APPLY CLASS MAPPING
    # ======================================================================

    df[
        "CURATED_CLASS"
    ] = df[
        "CLASS_RAW"
    ].apply(
        map_polymer_class
    )


    df.loc[

        df[
            "EXCLUDED_FROM_MAIN_FIGURE"
        ],

        "CURATED_CLASS"

    ] = np.nan


    # ======================================================================
    # 11. MAPPING STATUS
    # ======================================================================

    def classification_status(
        row
    ):

        if row[
            "EXCLUDED_FROM_MAIN_FIGURE"
        ]:

            return "Excluded"


        if pd.notna(
            row[
                "CURATED_CLASS"
            ]
        ):

            return "Mapped"


        return "Unmapped"


    df[
        "MAPPING_STATUS"
    ] = df.apply(
        classification_status,
        axis=1
    )


    # ======================================================================
    # 12. RAW CLASS AUDIT
    # ======================================================================

    CLASS_AUDIT = (

        df

        .groupby(
            [
                "CLASS_RAW",
                "CURATED_CLASS",
                "MAPPING_STATUS"
            ],
            dropna=False
        )

        .agg(

            n_assignments=(
                "CLASS_RAW",
                "size"
            ),

            n_polymers=(
                "PLASTIC_DISPLAY",
                "nunique"
            )
        )

        .reset_index()

        .sort_values(
            "n_assignments",
            ascending=False
        )
    )


    CLASS_AUDIT.to_csv(

        OUTPUT_DIR
        / "00_raw_class_mapping_audit.csv",

        index=False
    )


    # ======================================================================
    # 13. UNMAPPED AUDIT
    # ======================================================================

    UNMAPPED = (

        df[
            df[
                "MAPPING_STATUS"
            ]
            ==
            "Unmapped"
        ]

        .groupby(
            "CLASS_RAW"
        )

        .agg(

            n_assignments=(
                "CLASS_RAW",
                "size"
            ),

            n_polymers=(
                "PLASTIC_DISPLAY",
                "nunique"
            ),

            polymers=(
                "PLASTIC_DISPLAY",
                lambda x:
                    "; ".join(
                        sorted(
                            set(
                                x
                            )
                        )
                    )
            )
        )

        .reset_index()

        .sort_values(
            "n_assignments",
            ascending=False
        )
    )


    UNMAPPED.to_csv(

        OUTPUT_DIR
        / "01_unmapped_classes_for_review.csv",

        index=False
    )


    # ======================================================================
    # 14. EXCLUDED CLASS AUDIT
    # ======================================================================

    EXCLUDED = (

        df[
            df[
                "MAPPING_STATUS"
            ]
            ==
            "Excluded"
        ]

        .groupby(
            "CLASS_RAW"
        )

        .agg(

            n_assignments=(
                "CLASS_RAW",
                "size"
            ),

            n_polymers=(
                "PLASTIC_DISPLAY",
                "nunique"
            )
        )

        .reset_index()

        .sort_values(
            "n_assignments",
            ascending=False
        )
    )


    EXCLUDED.to_csv(

        OUTPUT_DIR
        / "02_excluded_classes.csv",

        index=False
    )


    # ======================================================================
    # 15. CURATED DATA
    # ======================================================================

    CURATED = df[
        df[
            "CURATED_CLASS"
        ].notna()
    ].copy()


    # ======================================================================
    # 16. COVERAGE AUDIT
    # ======================================================================

    TOTAL_BY_POLYMER = (

        df

        .groupby(
            "PLASTIC_DISPLAY"
        )

        .size()

        .rename(
            "total_assignments"
        )
    )


    CURATED_BY_POLYMER = (

        CURATED

        .groupby(
            "PLASTIC_DISPLAY"
        )

        .size()

        .rename(
            "curated_assignments"
        )
    )


    EXCLUDED_BY_POLYMER = (

        df[
            df[
                "MAPPING_STATUS"
            ]
            ==
            "Excluded"
        ]

        .groupby(
            "PLASTIC_DISPLAY"
        )

        .size()

        .rename(
            "excluded_assignments"
        )
    )


    COVERAGE = pd.concat(

        [
            TOTAL_BY_POLYMER,
            CURATED_BY_POLYMER,
            EXCLUDED_BY_POLYMER
        ],

        axis=1
    )


    COVERAGE = COVERAGE.fillna(
        0
    )


    COVERAGE[
        "curated_coverage_pct"
    ] = (

        100

        *
        COVERAGE[
            "curated_assignments"
        ]

        /
        COVERAGE[
            "total_assignments"
        ]
    )


    COVERAGE[
        "excluded_pct"
    ] = (

        100

        *
        COVERAGE[
            "excluded_assignments"
        ]

        /
        COVERAGE[
            "total_assignments"
        ]
    )


    COVERAGE = COVERAGE.reindex(
        PLASTIC_ORDER
    )


    COVERAGE.to_csv(

        OUTPUT_DIR
        / "03_curated_taxonomy_coverage_by_polymer.csv"
    )


    print("\n" + "=" * 110)
    print("CURATED TAXONOMY COVERAGE")
    print("=" * 110)

    print(
        COVERAGE.round(
            1
        )
    )


    # ======================================================================
    # 17. COUNT CURATED CLASSES
    # ======================================================================

    COUNTS = (

        CURATED

        .groupby(
            [
                "PLASTIC_DISPLAY",
                "CURATED_CLASS"
            ]
        )

        .size()

        .reset_index(
            name="count"
        )
    )


    # ======================================================================
    # 18. CURATED TOTALS PER POLYMER
    # ======================================================================

    CURATED_TOTALS = (

        COUNTS

        .groupby(
            "PLASTIC_DISPLAY"
        )[
            "count"
        ]

        .sum()

        .rename(
            "curated_total"
        )

        .reset_index()
    )


    COUNTS = COUNTS.merge(

        CURATED_TOTALS,

        on="PLASTIC_DISPLAY",

        how="left"
    )


    COUNTS[
        "within_plastic_pct"
    ] = (

        100

        *
        COUNTS[
            "count"
        ]

        /
        COUNTS[
            "curated_total"
        ]
    )


    # ======================================================================
    # 19. OVERALL CLASS PREVALENCE
    # ======================================================================

    OVERALL_COUNTS = (

        CURATED

        .groupby(
            "CURATED_CLASS"
        )

        .size()

        .rename(
            "overall_count"
        )

        .reset_index()
    )


    OVERALL_TOTAL = len(
        CURATED
    )


    COUNTS = COUNTS.merge(

        OVERALL_COUNTS,

        on="CURATED_CLASS",

        how="left"
    )


    # ======================================================================
    # 20. ENRICHMENT
    # ======================================================================

    PSEUDOCOUNT = 0.5


    COUNTS[
        "log2_enrichment"
    ] = np.log2(

        (
            COUNTS[
                "count"
            ]
            +
            PSEUDOCOUNT
        )

        /

        (
            COUNTS[
                "curated_total"
            ]
            +
            PSEUDOCOUNT
        )

        /

        (
            (
                COUNTS[
                    "overall_count"
                ]
                +
                PSEUDOCOUNT
            )

            /

            (
                OVERALL_TOTAL
                +
                PSEUDOCOUNT
            )
        )
    )


    # ======================================================================
    # 21. DISPLAY FILTER
    # ======================================================================

    MIN_COUNT_IN_ONE_POLYMER = 3

    MIN_PERCENT_IN_ONE_POLYMER = 2.0


    CLASS_FILTER = (

        COUNTS

        .groupby(
            "CURATED_CLASS"
        )

        .agg(

            max_count=(
                "count",
                "max"
            ),

            max_percent=(
                "within_plastic_pct",
                "max"
            ),

            total_count=(
                "count",
                "sum"
            ),

            n_polymers=(
                "PLASTIC_DISPLAY",
                "nunique"
            )
        )

        .reset_index()
    )


    CLASS_FILTER[
        "include"
    ] = (

        (
            CLASS_FILTER[
                "max_count"
            ]
            >=
            MIN_COUNT_IN_ONE_POLYMER
        )

        |

        (
            CLASS_FILTER[
                "max_percent"
            ]
            >=
            MIN_PERCENT_IN_ONE_POLYMER
        )
    )


    DISPLAY_CLASSES = (

        CLASS_FILTER[
            CLASS_FILTER[
                "include"
            ]
        ][
            "CURATED_CLASS"
        ]

        .tolist()
    )


    # ======================================================================
    # 22. ORDER CLASSES
    # ======================================================================

    CLASS_ORDER = (

        COUNTS[
            COUNTS[
                "CURATED_CLASS"
            ].isin(
                DISPLAY_CLASSES
            )
        ]

        .groupby(
            "CURATED_CLASS"
        )[
            "count"
        ]

        .sum()

        .sort_values(
            ascending=False
        )

        .index

        .tolist()
    )


    # ======================================================================
    # 23. COMPLETE PLOT GRID
    # ======================================================================

    GRID = (

        pd.MultiIndex

        .from_product(

            [
                PLASTIC_ORDER,
                CLASS_ORDER
            ],

            names=[
                "PLASTIC_DISPLAY",
                "CURATED_CLASS"
            ]
        )

        .to_frame(
            index=False
        )
    )


    PLOT_DF = GRID.merge(

        COUNTS,

        on=[
            "PLASTIC_DISPLAY",
            "CURATED_CLASS"
        ],

        how="left"
    )


    PLOT_DF[
        "count"
    ] = PLOT_DF[
        "count"
    ].fillna(
        0
    )


    # ======================================================================
    # 24. RESTORE CURATED TOTALS
    # ======================================================================

    curated_total_lookup = (

        CURATED_TOTALS

        .set_index(
            "PLASTIC_DISPLAY"
        )[
            "curated_total"
        ]

        .to_dict()
    )


    PLOT_DF[
        "curated_total"
    ] = (

        PLOT_DF[
            "PLASTIC_DISPLAY"
        ]

        .map(
            curated_total_lookup
        )
    )


    PLOT_DF[
        "within_plastic_pct"
    ] = (

        100

        *
        PLOT_DF[
            "count"
        ]

        /
        PLOT_DF[
            "curated_total"
        ]
    )


    # ======================================================================
    # 25. RESTORE OVERALL COUNTS
    # ======================================================================

    overall_lookup = (

        OVERALL_COUNTS

        .set_index(
            "CURATED_CLASS"
        )[
            "overall_count"
        ]

        .to_dict()
    )


    PLOT_DF[
        "overall_count"
    ] = (

        PLOT_DF[
            "CURATED_CLASS"
        ]

        .map(
            overall_lookup
        )
    )


    PLOT_DF[
        "log2_enrichment"
    ] = np.log2(

        (
            PLOT_DF[
                "count"
            ]
            +
            PSEUDOCOUNT
        )

        /

        (
            PLOT_DF[
                "curated_total"
            ]
            +
            PSEUDOCOUNT
        )

        /

        (
            (
                PLOT_DF[
                    "overall_count"
                ]
                +
                PSEUDOCOUNT
            )

            /

            (
                OVERALL_TOTAL
                +
                PSEUDOCOUNT
            )
        )
    )


    # ======================================================================
    # 26. PLOT-SPECIFIC EXCLUSIONS
    # ======================================================================

    PLOT_EXCLUSIONS = [

        {
            "polymer":
                "PS",

            "class":
                "Polyethylene glycols (PEGs)",

            "reason":
                "PEG assignment considered chemically implausible for "
                "interpretation of PS-associated class landscape."
        }
    ]


    PLOT_EXCLUSION_ROWS = []


    for exclusion in PLOT_EXCLUSIONS:

        mask = (

            (
                PLOT_DF[
                    "PLASTIC_DISPLAY"
                ]
                ==
                exclusion[
                    "polymer"
                ]
            )

            &

            (
                PLOT_DF[
                    "CURATED_CLASS"
                ]
                ==
                exclusion[
                    "class"
                ]
            )
        )


        if mask.any():

            old_count = PLOT_DF.loc[
                mask,
                "count"
            ].iloc[
                0
            ]


            old_pct = PLOT_DF.loc[
                mask,
                "within_plastic_pct"
            ].iloc[
                0
            ]


            PLOT_EXCLUSION_ROWS.append({

                "polymer":
                    exclusion[
                        "polymer"
                    ],

                "class":
                    exclusion[
                        "class"
                    ],

                "original_count":
                    old_count,

                "original_within_polymer_pct":
                    old_pct,

                "reason":
                    exclusion[
                        "reason"
                    ]
            })


            PLOT_DF.loc[
                mask,
                "count"
            ] = 0


            PLOT_DF.loc[
                mask,
                "within_plastic_pct"
            ] = 0


            PLOT_DF.loc[
                mask,
                "log2_enrichment"
            ] = np.nan


    PLOT_EXCLUSION_TABLE = pd.DataFrame(
        PLOT_EXCLUSION_ROWS
    )


    PLOT_EXCLUSION_TABLE.to_csv(

        OUTPUT_DIR
        / "04_plot_specific_exclusions.csv",

        index=False
    )


    # ======================================================================
    # 27. SAVE FINAL PLOT DATA
    # ======================================================================

    PLOT_DF.to_csv(

        OUTPUT_DIR
        / "05_final_bubble_plot_data.csv",

        index=False
    )


    CLASS_FILTER.to_csv(

        OUTPUT_DIR
        / "06_class_display_filter_audit.csv",

        index=False
    )


    # ======================================================================
    # 28. TOP CLASSES BY POLYMER
    # ======================================================================

    TOP_BY_POLYMER_ROWS = []


    for plastic in PLASTIC_ORDER:

        d = (

            COUNTS[
                COUNTS[
                    "PLASTIC_DISPLAY"
                ]
                ==
                plastic
            ]

            .sort_values(
                "within_plastic_pct",
                ascending=False
            )

            .head(
                10
            )
        )


        TOP_BY_POLYMER_ROWS.append(
            d
        )


    TOP_BY_POLYMER = pd.concat(
        TOP_BY_POLYMER_ROWS,
        ignore_index=True
    )


    TOP_BY_POLYMER.to_csv(

        OUTPUT_DIR
        / "07_top_curated_classes_by_polymer.csv",

        index=False
    )


    # ======================================================================

    PLOT_DF.to_csv(source / "Figure1D_chemical_class_landscape.csv", index=False)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path(os.getenv("POLYMER_STUDY_DIR", "/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY")))
    parser.add_argument("--output", type=Path)
    args, unknown = parser.parse_known_args()
    if unknown and not all(x == "-f" or x.endswith(".json") for x in unknown):
        parser.error(f"Unexpected arguments: {unknown}")
    study = args.study
    if not study.is_dir() and str(study).startswith("/content/drive/"):
        from google.colab import drive
        if not Path("/content/drive/MyDrive").is_dir():
            drive.mount("/content/drive", force_remount=False)
    source = args.output or study / "RESULTS/MANUSCRIPT_FINAL_FIGURES/FIGURE_1_MOLECULAR_LANDSCAPE_V2_REPRODUCED"
    source.mkdir(parents=True, exist_ok=True)
    analyze_sharing(study, source)
    analyze_elemental(study, source)
    analyze_classes(study, source)
    print("Figure 1 analysis tables saved to:", source)

if __name__ == "__main__":
    main()
