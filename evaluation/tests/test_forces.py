from evaluation.core.forces import ForceSpec, velocity_kick


def test_velocity_kick_defaults_to_the_semantics_of_force_spec():
    spec = velocity_kick(1.5, "left")

    assert spec.push_semantics == ForceSpec.push_semantics == "add"
    assert 'external_push_semantics = "add"' in spec.to_wbic_override()
