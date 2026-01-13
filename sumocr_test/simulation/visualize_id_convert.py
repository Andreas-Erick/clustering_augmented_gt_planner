from sumocr.interface.id_mapper import IdDomain


def print_id_mappings(sim):

    print("=" * 40)
    print("CR ID ↔ SUMO ID")

    for t in sorted(sim.obstacle_states.keys()):
        print(f"\n Time Step {t}:")
        for cr_id in sim.obstacle_states[t].keys():
            try:
                sumo_id = sim._id_mapper.cr2sumo(cr_id, IdDomain.OBSTACLE_VEHICLE)
            except KeyError:
                sumo_id = "(not found)"
            print(f"  CR ID: {cr_id}  <-->  SUMO ID: {sumo_id}")
    for sumo_id, cr_id in sim._id_mapper._sumo2cr.items():
        print(f"  Original SUMO ID: {sumo_id}  -->  CR ID: {cr_id}")
