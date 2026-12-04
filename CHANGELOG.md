<!--
SPDX-FileCopyrightText: 2021 Helmholtz-Zentrum für Umweltforschung GmbH - UFZ

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Changelog

## Unreleased
[List of commits](https://git.ufz.de/rdm-software/saqc/-/compare/v2.10.1..main)
### Added
### Changed
### Removed
### Fixed
### Deprecated


## [2.10.1](https://git.ufz.de/rdm-software/saqc/-/tags/v2.10.0) - 2026-12-04
[List of commits](https://git.ufz.de/rdm-software/saqc/-/compare/v2.10.0..v2.10.1)
### Added
- `transferFlags` inner-join-aligns source and target
### Changed
- `flagging` functions append and align squeezed columns of their flags output to `target`, if `target` is given
- `transferFlags`does not append nan columns to target history (for squeeze=False)
### Removed
### Fixed
- Appending to empty target implicitly via *source-target* workflow does not fail for empty target
- Search space for `FitFlagRange` parameters is now constraint to valid parameterspace
### Deprecated


## [2.10.0](https://git.ufz.de/rdm-software/saqc/-/tags/v2.10.0) - 2026-08-24
[List of commits](https://git.ufz.de/rdm-software/saqc/-/compare/v2.9.1..v2.10.0)
### Added
### Changed
- Flagging functions append and align squeezed flag-history columns to `target` if `target` already exists
- `flagGeneric`, `orGroup`, `andGroup`: if `field` and `target` indices are not aligned, flags are appended to `target` using an inner join on timestamps
- `orGroup` and `andGroup` allow multiple `field` values for a single group
- `register`: added mandatory parameter `mode`
### Removed
- Removed support for Python 3.11
- Removed deprecated global parameter `regex`
- Removed deprecated methods `SaQC.flagMissing`, `SaQC.flagPatternByDTW`, `SaQC.selectTime`, and `SaQC.transform`
- Removed deprecated function `calculateDistanceByDTW`
### Fixed
### Deprecated


## [2.9.1](https://git.ufz.de/rdm-software/saqc/-/tags/v2.9.1) - 2026-06-29
[List of commits](https://git.ufz.de/rdm-software/saqc/-/compare/v2.9.0..v2.9.1)
### Added
- `SaQC.flagConstants`: Default value for parameter `thresh`
### Changed
### Removed
### Fixed
- Pydantic error when passing non-float values to `flag`
### Deprecated


## [2.9.0](https://git.ufz.de/rdm-software/saqc/-/tags/v2.9.0) - 2026-06-24
[List of commits](https://git.ufz.de/rdm-software/saqc/-/compare/v2.8.0...v2.9.0)
### Added
- `SaQC.calibratePipeline`: `x_scaling` kw allows for scaling parameterisation along optimal solutions
- `options` module
- `SaQC.align`: `tolerance` keyword added: allows for extending validation scope when align-interpolating
- Python 3.14 support
- Support for ``pandas.Series` method calls in generic function strings
### Changed
`SaQC.flagPlateau`: switched wavelet provider from `scipy.signal.cwt` to `pywt.cwt`
### Removed
### Fixed
### Deprecated
- Option `saqc.core.history.AGGREGATION` in favor of `saqc.options.history.aggregation`
- Option `saqc.core.history.AGGRGEGATIONS` in favor of `saqc.options.history.aggregations`
- Option `saqc.funcs.tools._MPL_DEFAULT_BACKEND` in favor of `saqc.options.plotting.backend`
- Option `saqc.funcs.tools._TEST_MODE` in favor of `saqc.options.plotting.test_mode`
- Option `saqc.funcs.optisaqc.OPT_SEED` in favor of `saqc.options.optimization.seed`


## [2.8.0](https://git.ufz.de/rdm-software/saqc/-/tags/v2.8.0) - 2026-05-03
[List of commits](https://git.ufz.de/rdm-software/saqc/-/compare/v2.7.0...v2.8.0)
### Added
- Support for tuples and dictionaries in config files
- `start_date` and `end_date` keyword arguments can be used to determine seasonal masks
- history access tools added to `saqc.lib.tools`
  - `getHist` (retrieve a fields history dataframe)
  - `getMeta` (retrieve a fields meta list)
  - `getHistByKwarg` (retrieve a specific history Series of a fields)
- `start_date` and `end_date` keyword arguments can be used to determine seasonal masks
- data types `TimestampStr`, `DateIndexStr`, `PathStr`, `DateStringSlice`
- New documentation page describing Flags and Histories
### Changed
- `SaQC.setFlags`: parameter `override` now defaults to True
- `SaQC.flagRange`: Make the parameters `min` and `max` optional
- `SaQC.resample`: fixed redundant resampling window validation
- `start_date` and `end_date` keywords get passed through if function does not mask field.
- `SaQC.resample`: passing list of fields ensures unified alignment index in the results
- `SaQC.align`: passing list of fields ensures unified alignment index in the results
- Structure of the online documentation
- removed redundant documentation heading
### Removed
- Method `saqc.fitMomentFM`
- Deprecated method `SaQC.flagMVScores`
- Deprecated method `SaQC.flagRaise`
- Deprecated method `SaQC.flagMAD`
- Deprecated method `SaQC.flagByGrubbs`
- Deprecated method `SaQC.flagManual`
- Deprecated parameter `freq` in `SaQC.flagDriftFromNorm`
- Deprecated parameters `norm_func` and `model_func` to method `SaQC.flagZScore`
- Option to pass arguments of type dict to parameter `group` in `SaQC.andGroup` and `SaQC.orGroup`
- Option to pass the argument `"match"` to parameter  `method` in `SaQC.concatFlags`
- Support for arguments with prefix `inverse` to parameter `method` in `SaQC.concatFlags`
### Fixed
- `SaQC.resample`: fixed missing import when called with `squeeze=True`
- `SaQC.flagRange`: fixed missing multifield support
### Deprecated
- Global method parameter `regex`
- Method `SaQC.flagPatternByDTW`
- Method `SaQC.calculateDistanceByDTW`
- Method `SaQC.rolling`
- Method `SaQC.selectTime`
- Method `SaQC.transform`

## [2.7.0](https://git.ufz.de/rdm-software/saqc/-/tags/v2.7.0) - 2025-09-09
[List of commits](https://git.ufz.de/rdm-software/saqc/-/compare/v2.6.0...v2.7.0)
### Added
- `flagPlateaus`: added function to search and flag outlierish value plateaus of certain temporal extension
- `flagUniLOF`: added dispatch to Local Outlier Probability (*LoOP*) variant
- `flaguniLOF`: made `thresh` Optional
- `flagOffset`: added functionality for dynamic tolerance for the offset return
- `start_date`, `end_date`: option to limit flagging/processing to the given time range
- field types for methods annotations
### Changed
- Function parameter checking now based on pydantic
### Removed
### Fixed
- `flagConstants`: fixed bug where last `min_periods` will never get flagged
- importing `FILL_METHODS` from `lib.types` module for annotation usage in `curvefit`
- `resample` now only resamples additionally with the validation func, if it is parameterized to do so
- fixed bug where `setFlags` fails with empty data
### Deprecated
- Function `flagMissing` in favor of `flagNAN`

## [2.6.0](https://git.ufz.de/rdm-software/saqc/-/tags/v2.6.0) - 2024-04-15
[List of commits](https://git.ufz.de/rdm-software/saqc/-/compare/v2.5.0...v2.6.0)
### Added
- `reindex`: base reindexer function
- `flagGeneric`, `processGeneric`: target broadcasting and numpy array support
- `SaQC`: automatic translation of incoming flags
- Option to change the flagging scheme after initialization
- `flagByClick`: manually assign flags using a graphical user interface
- `SaQC`: support for selection, slicing and setting of items by subscription on `SaQC` objects
- `transferFlags` is a multivariate function
- `plot`: added `yscope` keyword
- `setFlags`: function to replace `flagManual`
- `flagUniLOF`: added parameter `slope_correct` to correct for overflagging at relatively steep data value slopes
- `History`: added option to change aggregation behavior
- "horizontal" axis / multivariate mode for `rolling`
- Translation scheme `AnnotatedFloatScheme`
### Changed
- `SaQC.flags` always returns a `DictOfSeries`
### Removed
- `SaQC` methods deprecated in version 2.4: `interpolate`, `interpolateIndex`, `interpolateInvalid`, `roll`, `linear`,`shift`, `flagCrossStatistics`
- Method `Flags.toDios` deprecated in version 2.4
- Method `DictOfSeries.index_of` method deprecated in version 2.4
- Option `"complete"` for parameter `history` of method `plot`
- Option `"cycleskip"` for parameter `ax_kwargs` of method `plot`
- Parameter `phaseplot` from method `plot`
### Fixed
- `flagConstants`: fixed flagging of rolling ramps
- `Flags`: add meta entry to imported flags
- group operations were overwriting existing flags
- `SaQC._construct` : was not working for inherited classes
- `processgeneric`: improved numpy function compatability
### Deprecated
- `flagManual` in favor of `setFlags`
- `inverse_**` options for `concatFlags` parameter `method` in favor of `invert=True`
- `flagRaise` with delegation to better replacements `flagZScore`, `flagUniLOF`, `flagJumps` or `flagOffset`
- `flagByGrubbs` with delegation to better replacements `flagZScore`, `flagUniLOF`s
- `flagMVScore` with delegation to manual application of the steps

## [2.5.0](https://git.ufz.de/rdm-software/saqc/-/tags/v2.5.0) - 2023-09-05
[List of commits](https://git.ufz.de/rdm-software/saqc/-/compare/v2.4.1...v2.5.0)
### Added
- WMO standard mean aggregations
- Function selection via strings for most function-expecting parameters
- `SaQC.plot`:
  - enable multivariate plots
  - keyword `plot_kwargs` to pass matplotlib related arguments
- CLI:
  - `--version` to print the SaQC version
  - `-ll` as a shorthand for `--log-level`
  - `--json-field` to use a non-root element of a json file.
  - basic json support for CLI config files, which are detected by `.json`-extension.
- `SaQC.flagScatterLowpass`: option to select function based on string names.
- Checks and unified error message for common function inputs.
### Changed
- Require pandas >= 2.0
- `SaQC.flagUniLOF` and `SaQC.assignUniLOF`: changed parameter `fill_na` to type `bool`.
- `SaQC.plot`:
   - changed default color for single variables to `black` with `80% transparency`
   - added seperate legend for flags
### Removed
- `SaQC.plot`: option to plot with complete history (`history="complete"`)
- Support for Python 3.8
### Fixed
- `SaQC.assignChangePointCluster` and `SaQC.flagChangePoints`: A tuple passed `min_period`
   was only recognised if `window` was also a tuple.
- `SaQC.propagateFlags` was overwriting existing flags
### Deprecated
- `SaQC.andGroup` and `SaQC.orGroup`: option to pass dictionaries to `group`.
- `SaQC.plot`:
  - `phaseplot` in favor of usage with `mode="biplot"`
  - `cyclestart` in favor of usage with `marker_kwargs`
- `SaQC.flagStatLowPass` in favor of `SaQC.flagScatterLowpass`

## [2.4.1](https://git.ufz.de/rdm-software/saqc/-/tags/v2.4.1) - 2023-06-22
[List of commits](https://git.ufz.de/rdm-software/saqc/-/compare/v2.4.0...v.2.4.1)
### Added
### Changed
- pin pandas to versions >= 2.0
### Removed
- removed deprecated `DictOfSeries.to_df`
### Fixed
### Deprecated

## [2.4.0](https://git.ufz.de/rdm-software/saqc/-/tags/v2.4.0) - 2023-04-25
[List of commits](https://git.ufz.de/rdm-software/saqc/-/compare/v2.3.0...v2.4.0)
### Added
- Methods `logicalAnd` and `logicalOr`
- `Flags` support slicing and column selection with `list` or a `pd.Index`.
- Expose the `History` via `SaQC._history`
- Config function `cv` (coefficient of variation)
### Changed
- Rename `interplateInvalid` to `interpolate`
- Rename `interpolateIndex` to `align`
- Rewrite of `dios.DictOfSeries`
### Removed
- Parameter `limit` from `align`
- Parameter `max_na_group_flags`, `max_na_flags`, `flag_func`, `freq_check` from `resample`
### Fixed
- `func` arguments in text configurations were not parsed correctly
- fail on duplicated arguments to test methods
- `reample` was not writing meta entries
- `flagByScatterLowpass` was overwriting existing flags
- `flagUniLOF` and `flagLOF` were overwriting existing flags
### Deprecated
- Deprecate `flagMVScore` parameters: `partition` in favor of `window`, `partition_min` in favor of `min_periods`, `min_periods` in favor of `min_periods_r`
- Deprecate `interpolate`, `linear` and `shift` in favor of `align`
- Deprecate `roll` in favor of `rolling`
- Deprecate `DictOfSeries.to_df` in favor of `DictOfSeries.to_pandas`
## [2.3.0](https://git.ufz.de/rdm-software/saqc/-/tags/v2.3.0) - 2023-01-17
[List of commits](https://git.ufz.de/rdm-software/saqc/-/compare/v2.2.1...v2.3.0)
### Added
- add option to not overwrite existing flags to `concatFlags`
- add option to pass existing axis object to `plot`
- python 3.11 support
- added Local Outlier Factor functionality
### Changed
- Remove all flag value restrictions from the default flagging scheme `FloatTranslator`
- Renamed `TranslationScheme.forward` to `TranslationScheme.toInternal`
- Renamed `TranslationScheme.backward` to `TranslationScheme.toExternal`
- Changed default value of the parameter `limit` for `SaQC.interpolateIndex` and `SaQC.interpolateInvalid` to ``None``
- Changed default value of the parameter ``overwrite`` for ``concatFlags`` to ``False``
- Deprecate ``transferFlags`` in favor of ``concatFlags``
### Removed
- python 3.7 support
### Fixed
- Error for interpolations with limits set to be greater than 2 (`interpolateNANs`)
- Error when fitting polynomials to irregularly sampled data (`fitPolynomial`)

## [2.2.1](https://git.ufz.de/rdm-software/saqc/-/tags/v2.2.1) - 2022-10-29
[List of commits](https://git.ufz.de/rdm-software/saqc/-/compare/v2.2.0...v2.2.1)
### Added
- data label to `plot` legend
### Changed
- `dfilter` default value inference to respect the function default value of `plot`
### Removed
### Fixed
- functions not handling `target` failed to overwrite existing variables

## [2.2.0](https://git.ufz.de/rdm-software/saqc/-/tags/v2.2.0) - 2022-10-28
[List of commits](https://git.ufz.de/rdm-software/saqc/-/compare/v2.1.0...v2.2.0)
### Added
- translation of `dfilter`
- new generic function `clip`
- parameter `min_periods` to `SaQC.flagConstants`
- function `fitLowpassFilter`
- tracking interpolation routines in `History`
### Changed
- test function interface changed to `func(saqc: SaQC, field: str | Sequence[str], *args, **kwargs)`
- lib function `butterFilter` returns `NaN` for too-short series
- `dfilter` default value precedence order
### Removed
- `closed` keyword in `flagJumps`
### Fixed
- fixed undesired behavior in `flagIsolated` for not harmonized data
- fixed failing translation of `dfilter`-defaults
- fixed unbound recursion error when interpolating with order-independent methods in `interpolateIndex`
- fixed not working min_periods condition if `window=None` in `assignZScore`
- fixed Exception occuring when fitting polynomials via `polyfit` to harmonized data, containing all-NaN gaps wider than the polynomial fitting window size.
- fixed bug in function parameter checking
- fixed bug one-off bug in `flagJumps`

## [2.1.0](https://git.ufz.de/rdm-software/saqc/-/tags/v2.1.0) - 2022-06-14
[List of commits](https://git.ufz.de/rdm-software/saqc/-/compare/v2.0.1...v2.1.0)
### Added
- documentation of global keywords
- generic documentation module `docurator.py`
- documentation of flagging constants
- `pyproject.toml`
- new function `progagateFlags`
- include function typehints in parameter documentation
- `label` parameter to the generic function `isflagged`
### Changed
- `flagOffsets` parameters `thresh` and `thresh_relative` are optional
- corrected false notion of the term *residual* (replace all occurences of *residue* by *residual*)
- `FILTER_NONE` and `FILTER_ALL` are top level constants (imported in `saqc.__init__`)
- renamed `maskTime` to `selectTime`
- `SaQC.data` returns `dios.DictOfSeries`
- `SaQC.flags` returns `dios.DictOfSeries` or `pd.DataFrame`
- `SaQC.data` and `SaQC.flags` are not mutated by function calls
- renamed `History.max` to `History.squeeze`
- renamed parameter `freq` of function flagByStray to `window`
- `DmpScheme`: set `DFILTER_DEFAULT` to 1 in order to not mask the flag 'OK'
### Removed
- data accessors `SaQC.result`, `SaQC.data_raw`, `SaQC.flags_raw`
### Fixed
- `flagOffset` failure on falsy `thresh`
- `flagCrossStatistics` failure on unaligned input variables
- `plot` data loss when using *dfilter* kwarg
- `correctDrift`: failure on single value intervals
- `concatFlags`: information loss by appending squeezed histories
- `interpolateInvalid`: replace flags by interpolated values
- `resample`: pass resampling function to  `history.appy()`
- `tools.seasonalMask`: mask swapping with `include_bounds=True`
- `flagGeneric`:
  - fixed inconsistent history meta writing
  - fixed handling of existing flags
- `proGeneeric`: fixed inconsistent history meta writing
- `docs`: removed documentation of data/flags parameters from automatic sphinx doc

## [2.0.1](https://git.ufz.de/rdm-software/saqc/-/tags/v2.0.1) - 2021-12-20
[List of commits](https://git.ufz.de/rdm-software/saqc/-/compare/v2.0.0...v2.0.1)
### Added
- CLI now accepts remote configuration and data files as URL
- new function `transferFlags`
- improved error messages from `flagGeneric` and `processGeneric`
- new `ax_kwargs` keyword to `SaQC.plot` function
### Changed
- generate documentation from the `develop` branch
- doctest is now ran upon push to the `develop` branch, failing doc snippets cause CI-pipeline to fail
- renamed function `flagCrossStatistic` to `flagCrossStatistics`
### Removed
- removed function `flagDriftFromScaledNorm`
- removed `stats` keywords and functionality from `SaQC.plot` function
### Fixed
- RDM/UFZ logos:
  - use the English versions of the respective images
  - use full URLs instead of the repository local URLs in `README.md`
- fix code snippets in `README.md`
- fix version confusion
- `copyField`: fix misleading error message
- `flagGeneric`: fix failure on empty data
- existing `target` variables led to function calls on `target` instead of `field`
- the functions `flagDriftFromNorm`, `flagDriftFromReference`, `flagCrossStatistics` and `flagMVScores` now properly support the field-target workflow
- `field` was not masked for resampling functions
- allow custom registered functions to overwrite built-ins.

## [2.0.0](https://git.ufz.de/rdm-software/saqc/-/tags/v2.0.0) - 2021-11-25
[List of commits](https://git.ufz.de/rdm-software/saqc/-/compare/v1.5.0...v2.0.0)

This release marks the beginning of a new release cycle. Basically the entire system got reworked between versions 1.4 and 2.0, a detailed changelog is not recoverable and/or useful.
