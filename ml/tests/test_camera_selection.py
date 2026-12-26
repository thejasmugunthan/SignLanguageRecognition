from scripts.train_camera import eligible


def scores(camera,connect,include):
    return dict(camera=dict(accuracy=camera),connect=dict(accuracy=connect),include=dict(accuracy=include))


def test_camera_selection_protects_both_datasets():
    baseline=scores(.6,.84,.87)
    assert eligible(scores(.7,.84,.87),baseline)
    assert not eligible(scores(.6,.9,.9),baseline)
    assert not eligible(scores(.7,.80,.87),baseline)
    assert not eligible(scores(.7,.84,.85),baseline)
