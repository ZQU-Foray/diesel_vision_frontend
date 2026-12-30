#include "diesel_vision_frontend/common/observation_wire_mapping.hpp"

#include <gtest/gtest.h>

namespace {
using diesel_vision_frontend::ArmorColor;
using diesel_vision_frontend::target_class_to_wire;
using diesel_vision_frontend::target_type_to_wire;
using diesel_vision_frontend::TargetClass;
using diesel_vision_frontend::wire_armor_color;
} // namespace

TEST(ObservationWireMapping, UnknownTargetTypeFailsClosed) {
  EXPECT_EQ(target_type_to_wire(-1), 0);
  EXPECT_EQ(target_type_to_wire(3), 0);
  EXPECT_EQ(target_type_to_wire(0), 1);
  EXPECT_EQ(target_type_to_wire(1), 2);
  EXPECT_EQ(target_type_to_wire(2), 3);
}

TEST(ObservationWireMapping, RmulOnlyArmorTargetClass) {
  EXPECT_EQ(target_class_to_wire(TargetClass::Armor), 1);
  EXPECT_EQ(target_class_to_wire(TargetClass::Unknown), 0);
  EXPECT_EQ(target_class_to_wire(TargetClass::EnergyMechanism), 0);
  EXPECT_EQ(target_class_to_wire(TargetClass::Outpost), 0);
  EXPECT_EQ(target_class_to_wire(TargetClass::Base), 0);
}

TEST(ObservationWireMapping, ArmorColorUsesWireEnumValues) {
  EXPECT_EQ(wire_armor_color(std::nullopt), 0);
  EXPECT_EQ(wire_armor_color(ArmorColor::Unknown), 0);
  EXPECT_EQ(wire_armor_color(ArmorColor::Red), 1);
  EXPECT_EQ(wire_armor_color(ArmorColor::Blue), 2);
}
