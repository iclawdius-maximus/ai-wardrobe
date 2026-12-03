import './polyfills';
import { registerRootComponent } from 'expo';

import App from './App';

// Secondary dev entry now routes straight into the Staged First-Run UI (plan v1).
registerRootComponent(App);
