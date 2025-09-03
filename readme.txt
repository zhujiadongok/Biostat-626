### Environment Setup

Please ensure the following R packages are installed:

- keras
- tensorflow
- caret
- nnet
- class
- readr
- dplyr

To install:
install.packages(c("keras", "tensorflow", "caret", "nnet", "class", "readr", "dplyr"))
keras::install_keras()


To run the code:
You can:
Option1:
The script includes interactive file prompts, which are in part 1 and part 4:
cat("Please select training.csv file...\n")
train_data <- read_csv(file.choose())
cat("Please select test1.csv file...\n")
test1_data <- read_csv(file.choose())

OR
Option2:
#train_data <- read_csv("D:/study/UMICH/Winter 25/Biostat 626/Midterm1/training.csv")
#test_data <- read_csv("D:/study/UMICH/Winter 25/Biostat 626/Midterm1/test1.csv")

The baseline algorithm takes about 7 minutes and the final algorithm takes about 4 minutes.