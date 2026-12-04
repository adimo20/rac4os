# Third-party data in rac4os

The rac4os code is licensed under EUPL-1.2 (see LICENSE). The classification files in
`rac4os/_data/` are not covered by that licence; they remain under their publishers' terms.
None of the publishers endorses rac4os.

## SEA 2021 — `sea2021.xml`
Systematik der Einnahmen und Ausgaben der privaten Haushalte, Ausgabe 2021
(file version of 18 September 2024).
Source: Statistisches Bundesamt (Destatis), Klassifikationsserver,
https://klassifikationsserver.de/klassService/thyme/variant/sea_2021
Licence: Datenlizenz Deutschland – Namensnennung – Version 2.0 (dl-de/by-2-0),
https://www.govdata.de/dl-de/by-2-0

## SEA 2021, refined descriptions — `sea_2021_augmented.json`
Modified version of `sea2021.xml`: descriptions of parent categories were generated
by a language model with rac4os's ClassificationsSystemAugmenter (<model>, <date>).
This is not an official Destatis publication.
Source of the original and licence: as above (dl-de/by-2-0); changes made by Adrian Montag.

## COICOP 2018 — `COICOP_2018_English_structure.xlsx`
Classification of Individual Consumption According to Purpose (COICOP) 2018, final structure.
Publisher: United Nations Statistics Division (UNSD),
https://unstats.un.org/unsd/classifications/coicop

## ICATUS 2016 — `UNSD_Time_Use_Statistics.csv`
International Classification of Activities for Time-Use Statistics 2016.
Publisher: United Nations Statistics Division (UNSD),
https://unstats.un.org/unsd/demographic-social/time-use/icatus-2016/tableview
Terms: <as for COICOP>