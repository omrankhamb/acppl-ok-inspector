/**
 * ============================================================================
 * FILE: frontend/src/main.jsx
 * PURPOSE: Entry point that mounts <App /> onto <div id="root"> in index.html.
 * ============================================================================
 *
 * LIBRARIES USED AND WHY WE NEED THEM:
 * - react / react-dom/client : Core UI framework & browser DOM renderer.
 * - bootstrap CSS            : Responsive grid, buttons, badges, progress bars.
 * - ./styles.css             : Custom dark-mode industrial theme styles.
 */
import React from 'react';
import ReactDOM from 'react-dom/client';
import 'bootstrap/dist/css/bootstrap.min.css';
import App from './App.jsx';
import './styles.css';

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
