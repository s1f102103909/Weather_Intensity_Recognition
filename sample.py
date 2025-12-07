# check_models.py
import timm

# "uniformerv2" という文字列を含む、事前学習済みのモデルを検索
available_models = timm.list_models('*eva02_small*', pretrained=True)

print("利用可能なUniformerV2モデル:")
for model_name in available_models:
    print(model_name)