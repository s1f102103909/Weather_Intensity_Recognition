from uniformerv2 import UniFormerV2
from models.uniformerv2_official import UniFormerV2 as OfficialUniFormerV2
model_name = 'K400_B16_8x224'  
uniformer_v2 = UniFormerV2(name=model_name)
uniformer_v2.load_weights(f'TFUniFormerV2_{model_name}.h5')

def create_uniformer_v2():
    """
    UniFormer V2モデルを作成する関数
    """
    model = uniformer_v2
    embed_dim = 768  # 'K400_B16_8x224'モデルのEmbed dimは768
    return model, embed_dim
                