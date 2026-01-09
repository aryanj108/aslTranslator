from data_collector import DataCollector
from model_trainer import ModelTrainer
from interpreter import Interpreter

def main():
    print("ASL Translator")
    print("Options:")
    print("1 - Collect data")
    print("2 - Train model")
    print("3 - Run interpreter")
    choice = input("Enter your choice: ")

    if choice == '1':
        dc = DataCollector()
        dc.collect()
    elif choice == '2':
        mt = ModelTrainer()
        mt.train()
    elif choice == '3':
        interp = Interpreter()
        interp.run()
    else:
        print("Invalid choice.")

if __name__ == "__main__":
    main()
