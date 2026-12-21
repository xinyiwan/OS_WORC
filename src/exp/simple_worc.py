import os
os.environ["NUMEXPR_MAX_THREADS"] = "192"  

import sys
sys.path.append('/projects/0/prjs1425/Osteosarcoma_WORC/WORC')
from WORC.facade.simpleworc import SimpleWORC

# These packages are only used in analysing the results
import pandas as pd
import json
import fastr
import glob
import helper
from helper import get_imgs_by_agegroup, create_overfit_splits, get_imgs_by_mrigroup, get_imgs_by_subtype, get_imgs_by_scanner, get_imgs_by_chemo, get_imgs_excluding_segmentations, get_dummy_imgs_by_modality, MERGED_META
from scanner_subset import add_batch_column

# Define the folder this script is in, so we can easily find the example data
script_path = '/scratch-shared/xwan/Osteosarcoma/tmp'

# Determine whether you would like to use WORC for binary_classification,
modus = 'binary_classification'

def main(experiment_name, modality, version, mode, type, overfit=0, combat=0, features_dir=None, dummy_from=None, exclude_stir=1, exclude_image=None):
    """Execute WORC Tutorial experiment."""
    # STIR is removed from T2W_FS in all analyses unless exclude_stir=0
    helper.EXCLUDE_STIR = bool(exclude_stir)
    # Single images left out, as (modality, folder) pairs, e.g. ('T1W', 'OS_000056_03')
    helper.EXCLUDED_IMAGES = set(exclude_image or [])
    if helper.EXCLUDED_IMAGES:
        print(f"Excluding images: {sorted(helper.EXCLUDED_IMAGES)}")
    if features_dir and combat == 1:
        raise ValueError('Use either --features_dir (features already harmonised) or --combat 1 (WORC ComBat), not both.')
    if dummy_from and (type != 'Huvos' or combat == 1 or features_dir):
        raise ValueError('--dummy_subjects_from only works with --label_type Huvos, and not with --combat 1 or --features_dir.')
    print(f"Running in folder: {script_path}.")
    # ---------------------------------------------------------------------------
    # Input
    # ---------------------------------------------------------------------------

    # File in which the labels (i.e. outcome you want to predict) is stated
    if type == 'Huvos':
        imagedatadir = f'/projects/0/prjs1425/Osteosarcoma_WORC/exp_data/{modality}/{version}'
        label_file = f'/projects/0/prjs1425/Osteosarcoma_WORC/exp_data/{modality}/{version}/clinical_features_with_{type}.csv'
        label_name = ['Huvosnew']
    if type == 'WIR':
        imagedatadir = f'/projects/0/prjs1425/Osteosarcoma_WORC/exp_data/WIR/{modality}/{version}'
        label_file = f'/projects/0/prjs1425/Osteosarcoma_WORC/exp_data/WIR/{modality}/{version}/clinical_features_with_{type}.csv'
        label_name = ['WIR_label']

    if (type == 'Children') or (type == 'AYA') or (type == 'Older_adults'):
        images_dict, segs_dict, exp_data_dir = get_imgs_by_agegroup(modality=modality, version=version, age_group=type, exp_name=type)
        imagedatadir = exp_data_dir
        label_file = os.path.join(exp_data_dir, 'clinical_features_with_Huvos.csv')
        label_name = ['Huvosnew']
    
    if (type == 'T1W+T1W_FS_C') or (type == 'T1W+T2W_FS') or (type =='T2W_FS+T1W_FS_C') or (type == 'T1W+T1W_FS_C+T2W_FS'):
        modalities = type.split('+')        
        images_dict, segs_dict, exp_data_dir = get_imgs_by_mrigroup(modalities=modalities, version=version, exp_name=type)
        imagedatadir = exp_data_dir
        label_file = os.path.join(exp_data_dir, 'clinical_features_with_Huvos.csv')
        label_name = ['Huvosnew']
    
    if type == 'Conventional_OS':
        images_dict, segs_dict, exp_data_dir = get_imgs_by_subtype(modality=modality, version=version, exp_name=type, subtype="conventional")
        imagedatadir = exp_data_dir
        label_file = os.path.join(exp_data_dir, 'clinical_features_with_Huvos.csv')
        label_name = ['Huvosnew']

    # Default Huvos run on T2W_FS: WORC would read the folder itself and so
    # include STIR. Build the images here instead, without STIR.
    stir_routed = (type == 'Huvos' and modality == 'T2W_FS' and helper.EXCLUDE_STIR)
    if stir_routed:
        images_dict, segs_dict, exp_data_dir = get_imgs_excluding_segmentations(modality=modality, version=version, exp_name='Huvos_noSTIR')
        imagedatadir = exp_data_dir
        label_file = os.path.join(exp_data_dir, 'clinical_features_with_Huvos.csv')
        label_name = ['Huvosnew']

    # T2W_FS without the STIR segmentations (see excluded_T2W_FS_STIR.csv and
    # src/revision/radiomics_heatmap). Only for --modality T2W_FS.
    if type == 'T2W_FS_noSTIR':
        if modality != 'T2W_FS':
            raise ValueError('T2W_FS_noSTIR needs --modality T2W_FS.')
        images_dict, segs_dict, exp_data_dir = get_imgs_excluding_segmentations(modality=modality, version=version, exp_name=type)
        imagedatadir = exp_data_dir
        label_file = os.path.join(exp_data_dir, 'clinical_features_with_Huvos.csv')
        label_name = ['Huvosnew']

    # Patients who had 2 MAP or 3 AP before surgery (CTX_pre_op_new)
    if type == 'CTX_2MAP_3AP':
        images_dict, segs_dict, exp_data_dir = get_imgs_by_chemo(modality=modality, version=version, exp_name=type, regimen='2 MAP or 3 AP')
        imagedatadir = exp_data_dir
        label_file = os.path.join(exp_data_dir, 'clinical_features_with_Huvos.csv')
        label_name = ['Huvosnew']

    if type == 'femur':
        images_dict, segs_dict, exp_data_dir = get_imgs_by_subtype(modality=modality, version=version, exp_name=type, subtype="loc_prim_code", col_name='loc_prim_code')
        imagedatadir = exp_data_dir
        label_file = os.path.join(exp_data_dir, 'clinical_features_with_Huvos.csv')
        label_name = ['Huvosnew']

    # Homogeneous sensitivity analysis: only patients whose images of this
    # modality are from a Philips scanner at 1.5 T (see scanner_subset.py)
    # Philips_1.5T_internal additionally drops external images (any vendor),
    # so the subgroup is Philips, 1.5 T and internal only.
    if type in ('Philips_1.5T', 'Philips_1.5T_internal'):
        images_dict, segs_dict, exp_data_dir = get_imgs_by_scanner(modality=modality, version=version, exp_name=type, manufacturer='PHILIPS', tesla='1.5',
                                                                   exclude_external=(type == 'Philips_1.5T_internal'))
        imagedatadir = exp_data_dir
        label_file = os.path.join(exp_data_dir, 'clinical_features_with_Huvos.csv')
        label_name = ['Huvosnew']

    # Clinical-only baseline: dummy images for the subjects of one modality
    # (e.g. T1W), so the baseline has the same subjects as that imaging model.
    if dummy_from:
        images_dict, segs_dict, exp_data_dir = get_dummy_imgs_by_modality(
            source_modality=dummy_from, version=version, exp_name=f'dummy_{dummy_from}')
        imagedatadir = exp_data_dir
        label_file = os.path.join(exp_data_dir, 'clinical_features_with_Huvos.csv')
        label_name = ['Huvosnew']

    # ComBat: add the manufacturer as the batch column of the label file.
    # Done here so the column always matches merged_output.csv for this run.
    if combat == 1:
        add_batch_column(label_file, MERGED_META, column='Manufacturer')

    image_file_name = 'image.nii.gz'
    segmentation_file_name = 'mask.nii.gz'

    coarse = False

    # Instead of the default tempdir, let's but the temporary output in a subfolder
    # in the same folder as this script
    tmpdir = os.path.join(script_path, experiment_name)
    print(f"Temporary folder: {tmpdir}.")

    # ---------------------------------------------------------------------------
    # The actual experiment
    # ---------------------------------------------------------------------------
    experiment = SimpleWORC(experiment_name)

    # Features: if --features_dir is given, WORC reads precomputed (harmonised)
    # feature files instead of images. This is how ComBat is run without
    # WORC's ComBat node (see harmonise_features.py).
    if features_dir:
        experiment.features_from_this_directory(features_dir,
                                                feature_file_name='features.hdf5',
                                                glob='*/',
                                                is_training=True)
    # Add dummy images from the directory
    elif dummy_from or (type == 'Children') or (type == 'AYA') or (type == 'Older_adults') \
        or (type == 'T1W+T1W_FS_C') or (type == 'T1W+T2W_FS') or \
        (type =='T2W_FS+T1W_FS_C') or (type == 'T1W+T1W_FS_C+T2W_FS') \
        or (type == 'Conventional_OS') or (type == 'femur') or (type == 'CTX_2MAP_3AP') or (type == 'T2W_FS_noSTIR') or stir_routed \
        or (type in ('Philips_1.5T', 'Philips_1.5T_internal')):
        experiment._images_train.append(images_dict)
        experiment._segmentations_train.append(segs_dict) 
    else:
        experiment.images_from_this_directory(imagedatadir,
                                            image_file_name=image_file_name,
                                            is_training=True)
        
        experiment.segmentations_from_this_directory(imagedatadir,
                                                    segmentation_file_name=segmentation_file_name,
                                                    is_training=True)
    
    # Add the clinical features as metadata
    experiment.semantics_from_this_file(os.path.join(imagedatadir, 'clinical_features.csv'))
    experiment.labels_from_this_file(label_file)
    experiment.predict_labels(label_name)

    # Set fixed splits
    if overfit == 1:
        create_overfit_splits(imagedatadir, n_splits=20)
        experiment.set_fixed_splits(os.path.join(imagedatadir,'patient_overfit_splits.csv'))
    else:
        experiment.set_fixed_splits(os.path.join(imagedatadir,'patient_splits.csv'))

    experiment.set_image_types(['MRI'])
    experiment.binary_classification(coarse=coarse)
    # Set the temporary directory
    experiment.set_tmpdir(tmpdir)
    # Add evaluation
    experiment.add_evaluation()

    # Change the config for including clinical features or not
    overrides = editconfig(mode=mode, combat=combat)
    experiment.add_config_overrides(overrides)
        
    # Run the experiment!
    experiment.execute()

    # ---------------------------------------------------------------------------
    # Analysis of results
    # ---------------------------------------------------------------------------

    # Locate output folder
    outputfolder = fastr.config.mounts['output']
    experiment_folder = os.path.join(outputfolder, 'WORC_' + experiment_name)

    print(f"Your output is stored in {experiment_folder}.")

    # Read the features for the first patient
    # NOTE: we use the glob package for scanning a folder to find specific files
    feature_files = glob.glob(os.path.join(experiment_folder,
                                           'Features',
                                           'features_*.hdf5'))

    if len(feature_files) == 0:
        raise ValueError('No feature files found: your network has failed.')

    feature_files.sort()
    featurefile_p1 = feature_files[0]
    features_p1 = pd.read_hdf(featurefile_p1)

    # Read the overall peformance
    performance_file = os.path.join(experiment_folder, 'performance_all_0.json')
    if not os.path.exists(performance_file):
        raise ValueError(f'No performance file {performance_file} found: your network has failed.')

    with open(performance_file, 'r') as fp:
        performance = json.load(fp)

    # Print the feature values and names
    print("Feature values from first patient:")
    for v, l in zip(features_p1.feature_values, features_p1.feature_labels):
        print(f"\t {l} : {v}.")

    # Print the output performance
    print("\n Performance:")
    stats = performance['Statistics']
    for k, v in stats.items():
        print(f"\t {k} {v}.")

def editconfig(mode=0, combat=0):

    """
    mode 0 - no semantic features
    mode 1 - with semantic features
    mode 2 - only use semantic features
    mode 3 - histogram + semantic features
    mode 4 - wavalet and log features
    mode 5 - wavelet features only
    mode 6 - small prespecified model: penalised logistic regression (L2) only,
             with a small search space (see constrained_lr_overrides)
    mode 7 - mode 6 + only shape and histogram features (small feature set)
    combat (separate flag, --combat 1): ComBat harmonisation over the
    'Manufacturer' batch. Can be added to any mode. The Manufacturer column
    is written to the label file before the run.

    mode 9 - mode 7 restricted to PyRadiomics features only
    mode 10 - logistic regression only (as mode 6), shape features only,
              from both PREDICT and PyRadiomics (toolbox 'All')
    Use modes 6-9 with --label_type Huvos. The label and data are unchanged;
    only the WORC configuration is restricted.
    """

    overrides = {
                'General': {
                    'AssumeSameImageAndMaskMetadata': 'True',
                    },
                'CrossValidation': {
                   'N_iterations': '20',
                  }
        }
    
    if mode not in range(11) or mode == 8:
        raise ValueError(f'Unknown mode {mode}. Valid modes: 0-7, 9 and 10 (mode 8 was removed; use --mode 7 --combat 1).')

    if mode == 1:
        # Add semantic features to existing overrides
        overrides['SelectFeatGroup'] = {
            'semantic_features': 'True'
        }
    if mode == 2:
        overrides['SelectFeatGroup'] = {
            'semantic_features': 'True',
            'shape_features': 'False',
            'histogram_features': 'False',
            'orientation_features': 'False',
            'texture_Gabor_features': 'False',
            'texture_GLCM_features': 'False',
            'texture_GLDM_features': 'False',
            'texture_GLCMMS_features': 'False',
            'texture_GLRLM_features': 'False',
            'texture_GLSZM_features': 'False',
            'texture_GLDZM_features': 'False',
            'texture_NGTDM_features': 'False',
            'texture_NGLDM_features': 'False',
            'texture_LBP_features': 'False',
            'dicom_features': 'False',
            'vessel_features': 'False',
            'phase_features': 'False',
            'fractal_features': 'False',
            'location_features': 'False',
            'rgrd_features': 'False',
            'original_features': 'True',
            'wavelet_features': 'False',
            'log_features': 'False',
        }
    if mode == 3:
            overrides['SelectFeatGroup'] = {
                'semantic_features': 'True',
                'shape_features': 'False',
                'histogram_features': 'True',
                'orientation_features': 'False',
                'texture_Gabor_features': 'False',
                'texture_GLCM_features': 'False',
                'texture_GLDM_features': 'False',
                'texture_GLCMMS_features': 'False',
                'texture_GLRLM_features': 'False',
                'texture_GLSZM_features': 'False',
                'texture_GLDZM_features': 'False',
                'texture_NGTDM_features': 'False',
                'texture_NGLDM_features': 'False',
                'texture_LBP_features': 'False',
                'dicom_features': 'False',
                'vessel_features': 'False',
                'phase_features': 'False',
                'fractal_features': 'False',
                'location_features': 'False',
                'rgrd_features': 'False',
                'original_features': 'True',
                'wavelet_features': 'False',
                'log_features': 'False',
            }
    if mode == 4:
        # Add semantic features and wavelet and log features to existing overrides
        overrides['SelectFeatGroup'] = {
            'semantic_features': 'True',
            'wavelet_features': 'True',
            'log_features': 'True',
        }
    if mode == 5:
        # Add only wavelet features to existing overrides
        overrides['SelectFeatGroup'] = {
            'semantic_features': 'False',
            'wavelet_features': 'True',
            'log_features': 'False',
        }

    # Modes 6-9: small, prespecified model (reviewer request)
    if mode in (6, 7, 9):
        # Restrict the search to penalised logistic regression
        overrides.update(constrained_lr_overrides())
    if mode in (7, 9):
        # Only shape and histogram features (original image, no wavelet/log)
        groups = {g: 'False' for g in ALL_FEATURE_GROUPS}
        groups['shape_features'] = 'True'
        groups['histogram_features'] = 'True'
        groups['original_features'] = 'True'
        overrides['SelectFeatGroup'] = groups
    if mode == 10:
        # Shape features only, from both toolboxes (PREDICT and PyRadiomics).
        # Same LR-only search as mode 6, so the model is small enough to fit.
        overrides.update(constrained_lr_overrides())
        groups = {g: 'False' for g in ALL_FEATURE_GROUPS}
        groups['shape_features'] = 'True'
        groups['original_features'] = 'True'
        groups['toolbox'] = 'All'
        overrides['SelectFeatGroup'] = groups
    if mode == 9:
        # Same as mode 7, but only features extracted by PyRadiomics.
        # PyRadiomics output here has no histogram (first-order) features
        # (extract_firstorder = False), so histogram is switched off to match.
        # The PREDICT 3D shape features are NaN, see the feature QC notes.
        overrides['SelectFeatGroup']['toolbox'] = 'PyRadiomics'
        overrides['SelectFeatGroup']['histogram_features'] = 'False'
    if combat == 1:
        # ComBat harmonisation: 'Manufacturer' must be a column in the label
        # file (clinical_features_with_Huvos.csv); main() writes it before the run.
        overrides['General']['ComBat'] = 'True'
        overrides['ComBat'] = {
            'language': 'python',
            'batch': 'Manufacturer',
            'mod': '[]',
            'par': '1',
            'eb': '1',
            'per_feature': '0',
            'excluded_features': 'sf_, of_, semf_, pf_',
        }
    return overrides


# All feature groups WORC can select (used to switch groups off)
ALL_FEATURE_GROUPS = [
    'shape_features', 'histogram_features', 'orientation_features',
    'texture_Gabor_features', 'texture_GLCM_features', 'texture_GLDM_features',
    'texture_GLCMMS_features', 'texture_GLRLM_features', 'texture_GLSZM_features',
    'texture_GLDZM_features', 'texture_NGTDM_features', 'texture_NGLDM_features',
    'texture_LBP_features', 'dicom_features', 'semantic_features',
    'coliage_features', 'vessel_features', 'phase_features', 'fractal_features',
    'location_features', 'rgrd_features', 'wavelet_features', 'log_features',
]


def constrained_lr_overrides():
    """
    WORC settings that restrict the search to one simple model.

    Idea: the default WORC search tries 5+ classifiers, many feature selection
    methods and about 1000 pipelines. With 50-75 training cases per fold this
    invites overfitting, so here:
      - only logistic regression is tried, with L2 penalty (lbfgs solver);
        the only searched parameter is the regularisation strength (LRC);
      - optional steps are switched off ('Use' = 0.0), so no feature selection
        by statistical test, PCA, Lasso/RF or RFE;
      - imputation uses the mean only; no resampling;
      - 100 search iterations instead of 1000.

    Note: 'Use' values are the chance that a step is used in the random search,
    so 0.0 means never used. LRC is sampled uniformly over (loc, loc + scale).
    """
    return {
        'Classification': {
            'classifiers': 'LR',
            'LRpenalty': 'l2',
            'LR_solver': 'lbfgs',
        },
        'Imputation': {
            'use': 'True',
            'strategy': 'mean',
        },
        'Featsel': {
            'Variance': '1.0',          # always drop near-constant features
            'GroupwiseSearch': 'False',  # use all selected feature groups
            'SelectFromModel': '0.0',
            'UsePCA': '0.0',
            'StatisticalTestUse': '0.0',
            'ReliefUse': '0.0',
            'RFE': '0.0',
        },
        'Resampling': {
            'Use': '0.0',
        },
        'HyperOptimization': {
            'N_iterations': '100',
        },
    }
        


if __name__ == '__main__':
    # command line argument parsing
    import argparse 
    parser = argparse.ArgumentParser(description='Run WORC for clinical features.')
    parser.add_argument('--exp_name', type=str, default='test',
                        help='Name of the experiment to run.')
    parser.add_argument('--modality', type=str, default='T1W',
                        help='Image modality to run.')
    parser.add_argument('--version', type=str, default='v0',
                        help='Version of segmentation to run.')
    parser.add_argument('--mode', type=int,
                        help='Mode to control the inclusion of clinical features')
    parser.add_argument('--label_type', type=str, default='Huvos',
                        help='Huvos, WIR, Children, AYA, Older_adults, Conventional_OS, femur, Philips_1.5T, Philips_1.5T_internal, CTX_2MAP_3AP, T2W_FS_noSTIR (needs --modality T2W_FS)')
    parser.add_argument('--overfit', type=int, default=0,
                        help='Whether to create overfit splits (1) or not (0)')
    parser.add_argument('--features_dir', type=str, default=None,
                        help='Folder of precomputed feature files (one subfolder per image, each with features.hdf5), e.g. from harmonise_features.py. WORC then does not read images.')
    parser.add_argument('--combat', type=int, default=0,
                        help='Add ComBat harmonisation over Manufacturer (1) or not (0). Works with any mode.')
    parser.add_argument('--exclude_stir', type=int, default=1,
                        help='Exclude STIR scans from the T2W_FS group in every analysis: 1 (default) or 0 to keep them.')
    parser.add_argument('--exclude_image', type=str, default=None,
                        help='Images to leave out, comma-separated MODALITY:FOLDER pairs, e.g. T1W:OS_000056_03. Other modalities of that subject stay.')
    parser.add_argument('--dummy_subjects_from', type=str, default=None,
                        help='Clinical-only baseline: run on the dummy images, using only the subjects of this modality (e.g. T1W, T2W_FS, T1W_FS_C), or of several joined by + (e.g. T1W+T1W_FS_C: subjects with all of them). Use with --label_type Huvos.')
    args = parser.parse_args()
    
    # print parsed arguments
    print(f"Experiment Name: {args.exp_name}")
    print(f"Modality: {args.modality}")
    print(f"Version: {args.version}")
    print(f"Mode: {args.mode}")
    print(f"Label Type: {args.label_type}") 
    print(f"Overfit: {args.overfit}")
    print(f"ComBat: {args.combat}")

    main(experiment_name=args.exp_name, modality=args.modality, version=args.version,
            mode=args.mode, type=args.label_type, overfit=args.overfit, combat=args.combat,
            features_dir=args.features_dir, dummy_from=args.dummy_subjects_from,
            exclude_stir=args.exclude_stir,
            exclude_image=[tuple(e.strip().split(':', 1)) for e in args.exclude_image.split(',') if e.strip()] if args.exclude_image else None)
