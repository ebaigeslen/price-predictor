"""Price prediction models, one folder per family of algorithms.

    training/linear_regression/   bag of words + Linear Regression, Random Forest, XGBoost
    training/neural_network/      bag of words + a vanilla and a deep neural network (PyTorch)
    training/llm/                 prompt / completion data for QLoRA fine-tuning of Llama 3.2 3B (training next)

Every model is a predictor: model(item) -> price in dollars, so hub.evaluate.evaluate(model, test) scores
them all the same way. Each family folder has a training_lab.ipynb that shows the inputs, the training and
the outputs step by step.
"""
