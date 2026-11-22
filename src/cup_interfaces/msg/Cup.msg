# One detected cup, in the frame given by CupArray.header (base_link).
uint8 UPRIGHT=0
uint8 TOPPLED=1
uint8 INVERTED=2
uint8 UNKNOWN=3

uint8 state
string cup_type                    # name from the cup_names parameter
geometry_msgs/Point rim_center     # center of the rim circle
geometry_msgs/Vector3 axis         # unit vector base -> rim (the way the opening faces)
float64 rim_radius
float64 length                     # base to rim
geometry_msgs/Point footprint_center  # center of the blob seen from above (z = table)
float64 footprint_radius           # enclosing circle of the blob, for collision objects
float64 confidence                 # 0..1
