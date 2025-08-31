# Forest Biomass Estimation Using Texture-Based Classification

A tropical rainforest vegetation classification and biomass estimation project using drone-based ultra-high resolution imagery and texture measurements

## Motivation

Accurate carbon storage assessment is essential for achieving carbon neutrality and establishing effective climate policies. Since carbon storage varies according to different vegetation types, biomass estimation by vegetation type must be conducted first.

### Problem We Aim to Solve

**Limitations of existing methods:**
- **Traditional field surveys**: Cost-intensive, time-consuming, and impossible in hard-to-reach areas
- **Pixel-based classification methods**: Use only individual pixel information without considering surrounding environment. Vulnerable to noise and show low performance in complex vegetation conditions

**Our approach:**
- **Texture-based classification**: Performs contextual analysis using NxN window information around pixels
- **Drone-based data**: Accurate data collection at low cost using ultra-high resolution orthoimages
- **Efficient learning with limited training data**: Achieves high performance with less labeled data compared to existing deep learning methods

This project implements and validates the methodology presented in Gajda(2024)'s paper "Optical Remote Sensing for Agroforestry Vegetation Segmentation & Biomass Estimation".

## Usage

Run all codes sequentially except for step1.
When mode selection appears, please select "dev".
Step1 has been replaced with a file due to the large size of tif files.
Please download the data and output folders from the following link:
https://owncloud.gwdg.de/index.php/s/dGgxTyiE05G1DVX

## Results

An error was discovered during the code refactoring process.
It was an error where results were produced by referencing incorrect previous files.
Currently, it is difficult to trace what factors caused those results.
Therefore, the current code shows significantly low discriminatory power of 51% for the rubber class.