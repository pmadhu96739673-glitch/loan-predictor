from pathlib import Path

import train_model


def test_prepare_training_data_works_with_string_columns(tmp_path):
    csv_path = tmp_path / "loan_data.csv"
    csv_path.write_text(
        "Gender,Married,Dependents,Education,Self_Employed,ApplicantIncome,CoapplicantIncome,LoanAmount,Loan_Amount_Term,Credit_History,Property_Area,Loan_Status\n"
        "Male,Yes,0,Graduate,No,5849,0,128,360,1,Urban,Y\n"
        "Female,No,1,Graduate,No,4583,1508,128,360,1,Rural,N\n",
        encoding="utf-8",
    )

    X, y = train_model.prepare_training_data(csv_path)

    assert X.shape[1] == 11
    assert y.shape[0] == 2
    assert X.iloc[0, 0] in {0, 1}
