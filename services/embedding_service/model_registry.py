class ModelRegistry:

    def __init__(self):
        self.models = {}

    def register(self, name, loader_function):
        """
        Register a model loader
        """
        self.models[name] = loader_function

    def get(self, name):
        """
        Get registered model loader
        """
        if name not in self.models:
            raise ValueError(f"Model {name} not registered")

        return self.models[name]

    def list_models(self):
        return list(self.models.keys())