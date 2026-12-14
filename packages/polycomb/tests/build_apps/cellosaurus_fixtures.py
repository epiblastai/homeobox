"""A few Cellosaurus entries for the cell line table tests."""

HEADER = """\
----------------------------------------------------------------------------
        CALIPHO group at the SIB - Swiss Institute of Bioinformatics
----------------------------------------------------------------------------
 Description: Cellosaurus: a knowledge resource on cell lines
 Version: {version}
 Last update: 22-October-2026
----------------------------------------------------------------------------
 ID         Identifier (cell line name)     Once; starts an entry
 //         Terminator                      Once; ends an entry
____________________________________________________________________________
"""

# Three entries in Cellosaurus's format: a hybrid with two species, a line
# with a secondary accession, and a problematic line whose synonym repeats its
# name in other casing.
ENTRIES = """\
ID   #16-15
AC   CVCL_KA96
DR   RCB; RCB4635
OX   NCBI_TaxID=10090; ! Mus musculus (Mouse)
OX   NCBI_TaxID=10116; ! Rattus norvegicus (Rat)
HI   CVCL_4032 ! P3X63Ag8.653
CA   Hybridoma
DT   Created: 22-08-17; Last updated: 21-03-23; Version: 3
//
ID   HeLa
AC   CVCL_0030
AS   CVCL_A596
SY   HELA; He-La; HeLa-CCL2
DR   ATCC; CCL-2
DR   GEO; GSM113863; extra
CC   Cell type: Epithelial cell; CL=CL_0000066.
CC   Derived from site: In situ; Uterus, cervix; UBERON=UBERON_0000002.
DI   NCIt; C27677; Human papillomavirus-related endocervical adenocarcinoma
DI   ORDO; Orphanet_213767; Human papillomavirus-related endocervical adenocarcinoma
OX   NCBI_TaxID=9606; ! Homo sapiens (Human)
SX   Female
AG   30Y6M
CA   Cancer cell line
DT   Created: 04-04-12; Last updated: 25-06-26; Version: 53
//
ID   KB
AC   CVCL_0372
SY   KB-3-1; He-La
CC   Problematic cell line: Contaminated. Shown to be a HeLa derivative.
OX   NCBI_TaxID=9606; ! Homo sapiens (Human)
HI   CVCL_0030 ! HeLa
SX   Female
CA   Cancer cell line
DT   Created: 04-04-12; Last updated: 25-06-26; Version: 40
//
"""


def write_file(path, version="57.0", entries=ENTRIES):
    path.write_text(HEADER.format(version=version) + entries)
    return path
