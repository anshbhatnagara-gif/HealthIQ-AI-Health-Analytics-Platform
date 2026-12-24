from dataclasses import dataclass


CLINICAL_CONTEXT_NOTICE = (
    'This educational explanation does not determine what a measurement means '
    'for an individual. Interpretation depends on personal clinical context.'
)


@dataclass(frozen=True, slots=True)
class MedicalTermExplanation:
    term: str
    simple_explanation: str
    beginner_meaning: str
    unit: str | None
    source_name: str
    source_url: str
    important_context: str
    clinical_context_note: str = CLINICAL_CONTEXT_NOTICE


MEDICAL_TERMS = (
    MedicalTermExplanation(
        term='Blood pressure',
        simple_explanation=(
            'Blood pressure describes the force of blood against the walls of '
            'the arteries.'
        ),
        beginner_meaning=(
            'A blood pressure reading has two numbers: one for when the heart '
            'beats and one for the time between beats.'
        ),
        unit='mmHg (millimeters of mercury)',
        source_name='National Heart, Lung, and Blood Institute — High Blood Pressure',
        source_url='https://www.nhlbi.nih.gov/health/high-blood-pressure',
        important_context=(
            'A reading is only one part of understanding blood pressure; '
            'measurement conditions and repeated readings matter.'
        ),
    ),
    MedicalTermExplanation(
        term='Systolic blood pressure',
        simple_explanation=(
            'Systolic pressure is the pressure in the arteries when the heart '
            'pumps blood.'
        ),
        beginner_meaning=(
            'It is the first, or top, number in a blood pressure reading.'
        ),
        unit='mmHg (millimeters of mercury)',
        source_name='National Heart, Lung, and Blood Institute — High Blood Pressure',
        source_url='https://www.nhlbi.nih.gov/health/high-blood-pressure',
        important_context=(
            'It is one part of a paired reading and is not interpreted by '
            'itself.'
        ),
    ),
    MedicalTermExplanation(
        term='Diastolic blood pressure',
        simple_explanation=(
            'Diastolic pressure is the pressure in the arteries between '
            'heartbeats, while the heart relaxes.'
        ),
        beginner_meaning=(
            'It is the second, or bottom, number in a blood pressure reading.'
        ),
        unit='mmHg (millimeters of mercury)',
        source_name='National Heart, Lung, and Blood Institute — High Blood Pressure',
        source_url='https://www.nhlbi.nih.gov/health/high-blood-pressure',
        important_context=(
            'It is one part of a paired reading and is not interpreted by '
            'itself.'
        ),
    ),
    MedicalTermExplanation(
        term='Heart rate',
        simple_explanation=(
            'Heart rate is how many times the heart beats in a given period, '
            'usually one minute.'
        ),
        beginner_meaning='It is a count of heartbeats per minute.',
        unit='beats per minute (bpm)',
        source_name='MedlinePlus — Pulse',
        source_url='https://medlineplus.gov/ency/article/003399.htm',
        important_context=(
            'Heart rate can vary with activity, age, body position, and other '
            'individual factors; resting and exercising readings are different '
            'contexts.'
        ),
    ),
    MedicalTermExplanation(
        term='Blood glucose',
        simple_explanation=(
            'Blood glucose, also called blood sugar, is glucose circulating in '
            'the blood and is an important source of energy for the body.'
        ),
        beginner_meaning='It is the amount of sugar measured in a blood sample.',
        unit='Commonly mg/dL or mmol/L; the laboratory specifies the unit.',
        source_name='MedlinePlus — Blood Glucose',
        source_url='https://medlineplus.gov/bloodglucose.html',
        important_context=(
            'Interpretation depends on the type of test and its timing in '
            'relation to food; this glossary does not interpret a result.'
        ),
    ),
    MedicalTermExplanation(
        term='Body temperature',
        simple_explanation=(
            'Body temperature is a measure of the body’s warmth.'
        ),
        beginner_meaning='It is the number shown by a thermometer.',
        unit='Degrees Celsius (°C) or degrees Fahrenheit (°F).',
        source_name='MedlinePlus — Body Temperature Norms',
        source_url='https://medlineplus.gov/ency/article/001982.htm',
        important_context=(
            'Temperature varies with factors such as age, activity, time of '
            'day, and how and where it is measured.'
        ),
    ),
    MedicalTermExplanation(
        term='BMI (body mass index)',
        simple_explanation=(
            'Body mass index is a calculation that relates weight to height.'
        ),
        beginner_meaning=(
            'It uses weight and height to produce a screening measure; it does '
            'not directly measure body fat.'
        ),
        unit='kg/m² (kilograms per square meter)',
        source_name='Centers for Disease Control and Prevention — About BMI',
        source_url='https://www.cdc.gov/bmi/about/index.html',
        important_context=(
            'BMI does not distinguish fat, muscle, or bone. Interpretation '
            'differs for children and adults and is not a complete assessment '
            'of an individual’s health.'
        ),
    ),
    MedicalTermExplanation(
        term='Cholesterol',
        simple_explanation=(
            'Cholesterol is a waxy, fat-like substance found in the body and '
            'used for functions such as making hormones.'
        ),
        beginner_meaning=(
            'A cholesterol test measures cholesterol-related amounts in blood, '
            'often as part of a lipid panel.'
        ),
        unit='Commonly mg/dL or mmol/L; the laboratory specifies the unit.',
        source_name='MedlinePlus — Cholesterol',
        source_url='https://medlineplus.gov/cholesterol.html',
        important_context=(
            'A lipid panel can include several measures, such as LDL, HDL, and '
            'triglycerides; a total cholesterol value alone does not describe '
            'the full picture.'
        ),
    ),
    MedicalTermExplanation(
        term='Hemoglobin',
        simple_explanation=(
            'Hemoglobin is an iron-containing protein in red blood cells that '
            'carries oxygen.'
        ),
        beginner_meaning=(
            'It is the oxygen-carrying protein measured in some blood tests.'
        ),
        unit='Commonly g/dL or g/L; the laboratory specifies the unit.',
        source_name='MedlinePlus — Hemoglobin Test',
        source_url='https://medlineplus.gov/lab-tests/hemoglobin-test/',
        important_context=(
            'Results may be considered with other blood-count measures and '
            'personal factors. Hemoglobin is different from hemoglobin A1C.'
        ),
    ),
    MedicalTermExplanation(
        term='HbA1C (hemoglobin A1C)',
        simple_explanation=(
            'Hemoglobin A1C (HbA1C) measures the percentage of hemoglobin '
            'proteins in red blood cells that have glucose attached.'
        ),
        beginner_meaning=(
            'It reflects average blood sugar levels over roughly the past three '
            'months rather than a single moment in time.'
        ),
        unit='Commonly % (percent) or mmol/mol; the laboratory specifies the unit.',
        source_name='MedlinePlus — Hemoglobin A1C (HbA1c) Test',
        source_url='https://medlineplus.gov/lab-tests/hemoglobin-a1c-hba1c-test/',
        important_context=(
            'HbA1C is different from a standard hemoglobin blood-count test '
            'and from a single fasting or post-meal blood glucose reading.'
        ),
    ),
    MedicalTermExplanation(
        term='Estimated average glucose (eAG)',
        simple_explanation=(
            'Estimated average glucose (eAG) is a calculated estimate of '
            'average blood sugar derived from an HbA1C measurement.'
        ),
        beginner_meaning=(
            'It expresses a multi-month HbA1C result in the same mg/dL or '
            'mmol/L units used by daily blood glucose meters.'
        ),
        unit='Commonly mg/dL or mmol/L; the laboratory specifies the unit.',
        source_name='MedlinePlus — Hemoglobin A1C (HbA1c) Test',
        source_url='https://medlineplus.gov/lab-tests/hemoglobin-a1c-hba1c-test/',
        important_context=(
            'Because eAG is calculated from HbA1C, it represents an estimated '
            'long-term average rather than a single fasting or point-in-time '
            'blood glucose measurement.'
        ),
    ),
    MedicalTermExplanation(
        term='HDL (high-density lipoprotein)',
        simple_explanation=(
            'HDL is a lipoprotein that carries cholesterol from other parts of '
            'the body back to the liver.'
        ),
        beginner_meaning=(
            'HDL is sometimes nicknamed “good cholesterol,” but that label is '
            'a simplification.'
        ),
        unit='Commonly mg/dL or mmol/L; the laboratory specifies the unit.',
        source_name='MedlinePlus — HDL: The “Good” Cholesterol',
        source_url='https://medlineplus.gov/hdlthegoodcholesterol.html',
        important_context=(
            'HDL is one part of a lipid profile; it does not by itself describe '
            'a person’s overall cardiovascular health.'
        ),
    ),
    MedicalTermExplanation(
        term='LDL (low-density lipoprotein)',
        simple_explanation=(
            'LDL is a lipoprotein that carries cholesterol in the blood.'
        ),
        beginner_meaning=(
            'LDL is sometimes nicknamed “bad cholesterol,” but that label is '
            'a simplification.'
        ),
        unit='Commonly mg/dL or mmol/L; the laboratory specifies the unit.',
        source_name='MedlinePlus — LDL: The “Bad” Cholesterol',
        source_url='https://medlineplus.gov/ldlthebadcholesterol.html',
        important_context=(
            'LDL is interpreted as part of a broader lipid profile and personal '
            'risk context, not as a standalone health conclusion.'
        ),
    ),
    MedicalTermExplanation(
        term='Triglycerides',
        simple_explanation=(
            'Triglycerides are a type of fat in the blood that the body can '
            'store and use for energy.'
        ),
        beginner_meaning=(
            'A triglyceride test measures this type of fat in a blood sample.'
        ),
        unit='Commonly mg/dL or mmol/L; the laboratory specifies the unit.',
        source_name='MedlinePlus — Triglycerides',
        source_url='https://medlineplus.gov/triglycerides.html',
        important_context=(
            'Test conditions, including whether the test was fasting, can '
            'matter when interpreting a result.'
        ),
    ),
)
