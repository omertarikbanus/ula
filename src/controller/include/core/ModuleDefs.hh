/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef MODULEDEFS_HH
#define MODULEDEFS_HH

#include "ModuleConfig.hh"

#define CREATE_MODULE(MGR, CLASS, VAR)                                \
  {                                                                   \
    VAR = new CLASS;                                                  \
    if (moduleConfig.count({VAR->getName(),VAR->getIndex()}) == 0)    \
      MGR->fatalError("CREATE_MODULE",                                \
                      "Could not find config for %s",                 \
                      VAR->getName());                                \
    ModuleConfig_t c                                                  \
      = moduleConfig.find({VAR->getName(),VAR->getIndex()})->second;  \
    MGR->addModule(VAR, c.period, c.offset, c.order);                 \
  }

#define DESTROY_MODULE(MGR, VAR)    \
  {                                 \
    MGR->removeModule(VAR);         \
    if (VAR) delete VAR;            \
    VAR = nullptr;                  \
  }

#define ACTIVATE_MODULE(MGR, VAR) MGR->activateModule(VAR)
#define DEACTIVATE_MODULE(MGR, VAR) MGR->deactivateModule(VAR)

#endif
