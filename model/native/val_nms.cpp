#include <algorithm>
#include <vector>

struct Box {
  float left, top, right, bottom, area;
  int index;
};

extern "C" void suppress(const float *rows, const int *order, int count,
                         int *parent) {
  std::vector<Box> kept[80];
  for (int rank = 0; rank < count; ++rank) {
    int index = order[rank];
    const float *row = rows + index * 7;
    float half_width = row[5] * .5f, half_height = row[6] * .5f;
    Box current{row[3] - half_width, row[4] - half_height,
                row[3] + half_width, row[4] + half_height, 0, index};
    current.area = std::max(current.right - current.left, 0.f) *
                   std::max(current.bottom - current.top, 0.f);
    auto &group = kept[static_cast<int>(row[1])];
    parent[index] = -1;
    for (const auto &other : group) {
      float width = std::min(current.right, other.right) -
                    std::max(current.left, other.left);
      float height = std::min(current.bottom, other.bottom) -
                     std::max(current.top, other.top);
      if (width <= 0 || height <= 0)
        continue;
      float intersection = width * height;
      if (intersection > .45f * (current.area + other.area - intersection)) {
        parent[index] = other.index;
        break;
      }
    }
    if (parent[index] == -1)
      group.push_back(current);
  }
}
